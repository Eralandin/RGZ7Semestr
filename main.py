# main.py — обновлённая версия
import tensorflow as tf
from keras import layers, models
from keras import backend as K
from keras.saving import register_keras_serializable
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from skimage import feature as skfeature
from skimage.feature.texture import graycomatrix, graycoprops
import re
import joblib

# Настройка устройства / стратегии
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        strategy = tf.distribute.MirroredStrategy()
        print(f'Number of devices: {strategy.num_replicas_in_sync}')
    except RuntimeError as e:
        print(e)
else:
    strategy = tf.distribute.get_strategy()
    print("GPU не обнаружены, используется CPU")


# -------------------------
# 1) Triplet / Embedding network
# -------------------------
def create_embedding_network(input_shape):
    """Создаёт сеть-эмбеддер (стираемся с той же архитектурой, что и в оригинале)."""
    with strategy.scope():
        model = models.Sequential([
            # 1-й блок
            layers.Conv2D(16, (3,3), activation='relu', input_shape=input_shape),
            layers.MaxPooling2D((2,2)),

            # 2-й блок
            layers.Conv2D(32, (3,3), activation='relu'),
            layers.MaxPooling2D((2,2)),

            # 3-й блок
            layers.Conv2D(64, (3,3), activation='relu'),
            layers.GlobalAveragePooling2D(),

            # Полносвязные слои
            layers.Dense(128, activation='relu'),  # промежуточный Dense
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu', name='embedding_dense')  # выходной embedding
        ])
        return model

def triplet_loss(alpha=0.2):
    def loss(y_true, y_pred):
        # y_pred — конкатенация [anchor, positive, negative] по последнему измерению
        anchor, positive, negative = y_pred[:, :128], y_pred[:, 128:256], y_pred[:, 256:]
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        basic_loss = pos_dist - neg_dist + alpha
        return tf.reduce_mean(tf.maximum(basic_loss, 0.0))
    return loss

def create_triplet_network(input_shape):
    """Создание полной Triplet network и возвращение модели + embedding-сети."""
    with strategy.scope():
        anchor_input = layers.Input(shape=input_shape, name='anchor_input')
        positive_input = layers.Input(shape=input_shape, name='positive_input')
        negative_input = layers.Input(shape=input_shape, name='negative_input')

        embedding_network = create_embedding_network(input_shape)

        anchor_emb = embedding_network(anchor_input)
        positive_emb = embedding_network(positive_input)
        negative_emb = embedding_network(negative_input)

        merged = layers.Concatenate()([anchor_emb, positive_emb, negative_emb])

        model = models.Model(inputs=[anchor_input, positive_input, negative_input], outputs=merged)
    return model, embedding_network


@register_keras_serializable()
def euclidean_distance(vectors):
    x, y = vectors
    return K.sqrt(K.maximum(K.sum(K.square(x - y), axis=1, keepdims=True), K.epsilon()))


def load_siamese_embedding_weights(embedding_model, siamese_path):
    print(f"Загрузка Siamese модели из {siamese_path}...")

    try:
        siamese_model = tf.keras.models.load_model(
            siamese_path,
            custom_objects={"euclidean_distance": euclidean_distance},
            compile=False
        )
    except Exception as e:
        print(f"[ERROR] Не удалось загрузить Siamese модель: {e}")
        return False

    # ВАЖНО: берем embedding backbone из слоя sequential
    try:
        embedding_old = siamese_model.get_layer("sequential")
    except:
        print("[ERROR] Не найден слой 'sequential' в siamese модели.")
        print("Доступные слои:", [l.name for l in siamese_model.layers])
        return False

    print("Переносим веса из Siamese → Triplet embedding network...")

    for l_new, l_old in zip(embedding_model.layers, embedding_old.layers):
        if len(l_new.get_weights()) > 0 and len(l_old.get_weights()) > 0:
            try:
                l_new.set_weights(l_old.get_weights())
            except Exception as e:
                print(f"[WARN] Не удалось загрузить веса для слоя {l_new.name}: {e}")

    print("Готово! Веса перенесены успешно.")
    return True


# -------------------------
# 2) Классические методы: LBP+SVM и GLCM+RandomForest
# -------------------------
def extract_lbp_features(images, num_points=24, radius=8):
    lbp_features = []
    for image in images:
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        lbp = skfeature.local_binary_pattern(gray, num_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, num_points + 3), range=(0, num_points + 2))
        hist = hist.astype('float32')
        hist /= (hist.sum() + 1e-7)
        lbp_features.append(hist)
    return np.array(lbp_features)

def extract_glcm_features(images, distances=[1, 3, 5], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    glcm_features = []
    for image in images:
        if len(image.shape) == 3:
            gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        else:
            gray = (image * 255).astype(np.uint8)
        # Ограничим уровни (levels) до 256
        glcm = graycomatrix(gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
        feature_vector = []
        for prop in properties:
            feature = graycoprops(glcm, prop)
            feature_vector.extend(feature.ravel())
        glcm_features.append(feature_vector)
    return np.array(glcm_features)

def train_classical_methods(x_train, y_train, x_test, y_test):
    """Обучение LBP+SVM и GLCM+RandomForest. Возвращает структуру results и LabelEncoder."""
    print("=== Обучение классических методов (LBP/SVM и GLCM/RandomForest) ===")
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)

    results = {}

    # LBP + SVM
    print("  LBP -> извлечение признаков...")
    lbp_train = extract_lbp_features(x_train)
    lbp_test = extract_lbp_features(x_test)
    print("  Обучение SVM...")
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm_model.fit(lbp_train, y_train_enc)
    svm_pred = svm_model.predict(lbp_test)
    svm_acc = accuracy_score(y_test_enc, svm_pred)
    print(f"  LBP+SVM accuracy: {svm_acc:.4f}")
    results['LBP_SVM'] = {'model': svm_model, 'accuracy': svm_acc, 'predictions': svm_pred, 'true_labels': y_test_enc}

    # GLCM + RandomForest
    print("  GLCM -> извлечение признаков...")
    glcm_train = extract_glcm_features(x_train)
    glcm_test = extract_glcm_features(x_test)
    print("  Обучение RandomForest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(glcm_train, y_train_enc)
    rf_pred = rf.predict(glcm_test)
    rf_acc = accuracy_score(y_test_enc, rf_pred)
    print(f"  GLCM+RandomForest accuracy: {rf_acc:.4f}")
    results['GLCM_RF'] = {'model': rf, 'accuracy': rf_acc, 'predictions': rf_pred, 'true_labels': y_test_enc}

    return results, le


# -------------------------
# 3) Загрузка NEU dataset и триплетов
# -------------------------
def extract_defect_class(filename):
    match = re.match(r'^([a-zA-Z]+)_', filename)
    if match:
        return match.group(1).lower()
    return "unknown"

def load_neu_surface_defect_data(data_path='model/train'):
    images = []
    labels = []
    if not os.path.exists(data_path):
        alternatives = ['~/model/train', '../model/train', './model/train', 'train', '../train']
        for alt in alternatives:
            if os.path.exists(alt):
                data_path = alt
                print(f"Найдена папка с данными: {data_path}")
                break
        else:
            raise ValueError(f"Папка {data_path} не существует! Проверьте путь.")
    print(f"Загрузка данных из: {data_path}")
    image_files = [f for f in os.listdir(data_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not image_files:
        raise ValueError("Не найдено изображений в указанной папке!")
    for img_file in image_files:
        img_path = os.path.join(data_path, img_file)
        cls = extract_defect_class(img_file)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Пропущено (не удалось загрузить): {img_file}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (200, 200))
        img = img.astype('float32') / 255.0
        images.append(img)
        labels.append(cls)
    print(f"Успешно загружено {len(images)} изображений. Классы: {set(labels)}")
    return np.array(images), np.array(labels)

def create_triplets(x, y, num_triplets_per_class=200):
    unique = np.unique(y)
    class_indices = {cls: np.where(y == cls)[0] for cls in unique}
    anchors, positives, negatives = [], [], []
    for cls in unique:
        indices = class_indices[cls]
        if len(indices) < 2:
            continue
        # ограничим количество триплетов на класс
        for _ in range(min(num_triplets_per_class, max(1, len(indices) * 2))):
            a, p = random.sample(list(indices), 2)
            other = [c for c in unique if c != cls]
            if not other:
                continue
            neg_cls = random.choice(other)
            n = random.choice(class_indices[neg_cls])
            anchors.append(x[a]); positives.append(x[p]); negatives.append(x[n])
    anchors = np.array(anchors); positives = np.array(positives); negatives = np.array(negatives)
    print(f"Создано триплетов: {len(anchors)}")
    return anchors, positives, negatives


# -------------------------
# 4) Тренировка Triplet Network (и попытка загрузить прежние веса)
# -------------------------
def train_triplet_network(pretrained_candidate_paths=None):
    print("Загрузка данных...")
    x_data, y_data = load_neu_surface_defect_data('model/train')
    if len(x_data) == 0:
        raise ValueError("Датасет пустой.")

    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.2, random_state=42, stratify=y_data
    )

    triplets_per_class = min(150, max(1, len(x_train) // max(1, len(np.unique(y_train))) // 3))
    anchors, positives, negatives = create_triplets(x_train, y_train, num_triplets_per_class=triplets_per_class)

    input_shape = (200, 200, 3)
    with strategy.scope():
        triplet_model, embedding_network = create_triplet_network(input_shape)
        # Попытка загрузить предобученные веса (если есть)
        siamese_weights_path = "siamese_surface_defect_model.h5"  # или указать другой файл
        success = load_siamese_embedding_weights(embedding_network, siamese_weights_path)

        if success:
            print("Triplet network ИСПОЛЬЗУЕТ веса Siamese модели!")
        else:
            print("Не удалось перенести веса, используется обучение с нуля.")

        triplet_model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss=triplet_loss(alpha=0.2))

    batch_size = 32 * max(1, strategy.num_replicas_in_sync)
    epochs = 50

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=1e-7),
        tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint('best_triplet_defect_model.h5', monitor='loss', save_best_only=True, mode='min')
    ]

    history = triplet_model.fit(
        [anchors, positives, negatives],
        np.zeros(len(anchors)),
        batch_size=batch_size,
        epochs=epochs,
        verbose=1,
        callbacks=callbacks,
        validation_split=0.1
    )

    return triplet_model, embedding_network, history, (x_test, y_test), (x_train, y_train)


# -------------------------
# 5) Визуализация, сохранение, тестирование
# -------------------------
def plot_comparison_results(triplet_history, classical_results):
    plt.figure(figsize=(15, 5))
    # Loss
    plt.subplot(1, 3, 1)
    plt.plot(triplet_history.history['loss'], label='Training Loss')
    if 'val_loss' in triplet_history.history:
        plt.plot(triplet_history.history['val_loss'], label='Validation Loss')
    plt.title('Triplet Network Loss'); plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()

    # Accuracy classical
    plt.subplot(1, 3, 2)
    methods = list(classical_results.keys())
    accuracies = [classical_results[m]['accuracy'] for m in methods]
    bars = plt.bar(methods, accuracies)
    plt.title('Accuracy Comparison: Classical Methods'); plt.ylim(0, 1)
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01, f'{acc:.3f}', ha='center')

    # Class distribution (из первого результата)
    plt.subplot(1, 3, 3)
    true_labels = list(classical_results.values())[0]['true_labels']
    unique, counts = np.unique(true_labels, return_counts=True)
    plt.pie(counts, labels=[f'Class {u}' for u in unique], autopct='%1.1f%%')
    plt.title('Test Set Class Distribution')

    plt.tight_layout()
    plt.savefig('methods_comparison.png')
    plt.show()

def save_models(triplet_model, embedding_network, classical_results):
    triplet_model.save('triplet_surface_defect_model.h5')
    print("Triplet модель сохранена как 'triplet_surface_defect_model.h5'")
    # Сохраняем embedding сеть отдельно
    embedding_network.save('surface_defect_embedding_network.h5')
    print("Embedding сеть сохранена как 'surface_defect_embedding_network.h5'")

    joblib.dump(classical_results['LBP_SVM']['model'], 'lbp_svm_model.pkl')
    joblib.dump(classical_results['GLCM_RF']['model'], 'glcm_rf_model.pkl')
    print("Классические модели сохранены (pkl).")

def test_triplet_network(embedding_network, x_test, y_test, num_tests=5):
    print("\nТестирование Triplet Network (по ближайшему соседу в embedding-space)...")
    test_embeddings = embedding_network.predict(x_test, verbose=0)
    for i in range(min(num_tests, len(x_test))):
        idx = random.randint(0, len(x_test) - 1)
        a_emb = test_embeddings[idx]
        a_label = y_test[idx]
        dists = np.linalg.norm(test_embeddings - a_emb, axis=1)
        dists[idx] = np.inf
        nearest = np.argmin(dists)
        print(f"Test {i+1}: anchor={a_label}, nearest={y_test[nearest]}, dist={dists[nearest]:.3f} -> {'OK' if a_label==y_test[nearest] else 'WRONG'}")


#AGDJDSGJSHDKJGHSKDJGHKDSJHGKJDSHGJHSDGHKSJHDGJKDSHGHSDKGJSDGHKSJHDKGJHSDKGJHKSJDHGKSJDHGKJ
#AGDJDSGJSHDKJGHSKDJGHKDSJHGKJDSHGJHSDGHKSJHDGJKDSHGHSDKGJSDGHKSJHDKGJHSDKGJHKSJDHGKSJDHGKJ
#AGDJDSGJSHDKJGHSKDJGHKDSJHGKJDSHGJHSDGHKSJHDGJKDSHGHSDKGJSDGHKSJHDKGJHSDKGJHKSJDHGKSJDHGKJ
def evaluate_triplet_network(embedding_network, x_test, y_test):
    """Оценка точности Triplet Network методом ближайшего соседа"""
    print("=== Оценка точности Triplet Network ===")
    
    # Получаем эмбеддинги для всех тестовых изображений
    test_embeddings = embedding_network.predict(x_test, verbose=0)
    
    # Кодируем метки для вычисления точности
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    
    correct = 0
    total = len(x_test)
    
    # Для каждого изображения находим ближайшего соседа
    for i in range(total):
        query_embedding = test_embeddings[i]
        query_label = y_test_encoded[i]
        
        # Вычисляем расстояния до всех других эмбеддингов
        distances = np.linalg.norm(test_embeddings - query_embedding, axis=1)
        
        # Исключаем само изображение
        distances[i] = float('inf')
        
        # Находим ближайшего соседа
        nearest_idx = np.argmin(distances)
        nearest_label = y_test_encoded[nearest_idx]
        
        if query_label == nearest_label:
            correct += 1
    
    accuracy = correct / total
    print(f"Точность Triplet Network (1-NN): {accuracy:.4f}")
    return accuracy

def evaluate_triplet_with_threshold(embedding_network, x_test, y_test, threshold=0.1):
    """Оценка точности с порогом расстояния"""
    print(f"=== Оценка Triplet Network с порогом {threshold} ===")
    
    test_embeddings = embedding_network.predict(x_test, verbose=0)
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    
    correct = 0
    total_predictions = 0
    
    for i in range(len(x_test)):
        query_embedding = test_embeddings[i]
        query_label = y_test_encoded[i]
        
        distances = np.linalg.norm(test_embeddings - query_embedding, axis=1)
        distances[i] = float('inf')
        
        nearest_idx = np.argmin(distances)
        nearest_distance = distances[nearest_idx]
        nearest_label = y_test_encoded[nearest_idx]
        
        # Учитываем только если расстояние меньше порога
        if nearest_distance < threshold:
            total_predictions += 1
            if query_label == nearest_label:
                correct += 1
    
    if total_predictions > 0:
        accuracy = correct / total_predictions
        coverage = total_predictions / len(x_test)
        print(f"Точность: {accuracy:.4f}")
        print(f"Покрытие: {coverage:.4f}")
        print(f"Количество предсказаний: {total_predictions}/{len(x_test)}")
    else:
        accuracy = 0
        coverage = 0
        print("Нет предсказаний ниже порога")
    
    return accuracy, coverage

def compute_precision_recall(embedding_network, x_test, y_test):
    """Вычисление precision и recall для каждого класса"""
    print("=== Precision-Recall по классам ===")
    
    test_embeddings = embedding_network.predict(x_test, verbose=0)
    unique_classes = np.unique(y_test)
    
    class_metrics = {}
    
    for cls in unique_classes:
        # Индексы текущего класса
        class_indices = np.where(y_test == cls)[0]
        
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        
        for idx in class_indices:
            query_embedding = test_embeddings[idx]
            query_label = y_test[idx]
            
            distances = np.linalg.norm(test_embeddings - query_embedding, axis=1)
            distances[idx] = float('inf')
            
            nearest_idx = np.argmin(distances)
            nearest_label = y_test[nearest_idx]
            
            if nearest_label == cls:
                true_positives += 1
            else:
                false_negatives += 1
            
            # Проверяем, не является ли этот query false positive для другого класса
            if nearest_label == cls and query_label != cls:
                false_positives += 1
        
        # Вычисляем метрики
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        class_metrics[cls] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': len(class_indices)
        }
        
        print(f"Класс {cls}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}, Support={len(class_indices)}")
    
    return class_metrics

def plot_final_comparison(triplet_accuracy, classical_results, class_metrics=None):
    """Финальное сравнение всех методов"""
    plt.figure(figsize=(15, 10))
    
    # 1. Сравнение общей точности
    plt.subplot(2, 2, 1)
    methods = ['Triplet Network'] + list(classical_results.keys())
    accuracies = [triplet_accuracy] + [classical_results[m]['accuracy'] for m in classical_results.keys()]
    
    bars = plt.bar(methods, accuracies, color=['lightgreen', 'skyblue', 'lightcoral'])
    plt.title('Сравнение точности методов')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Precision-Recall по классам для Triplet Network
    if class_metrics:
        plt.subplot(2, 2, 2)
        classes = list(class_metrics.keys())
        precisions = [class_metrics[cls]['precision'] for cls in classes]
        recalls = [class_metrics[cls]['recall'] for cls in classes]
        
        x = np.arange(len(classes))
        width = 0.35
        
        plt.bar(x - width/2, precisions, width, label='Precision', alpha=0.7)
        plt.bar(x + width/2, recalls, width, label='Recall', alpha=0.7)
        
        plt.xlabel('Классы')
        plt.ylabel('Score')
        plt.title('Triplet Network: Precision и Recall по классам')
        plt.xticks(x, classes, rotation=45)
        plt.legend()
        plt.ylim(0, 1)
    
    # 3. F1-score по классам
    if class_metrics:
        plt.subplot(2, 2, 3)
        classes = list(class_metrics.keys())
        f1_scores = [class_metrics[cls]['f1'] for cls in classes]
        supports = [class_metrics[cls]['support'] for cls in classes]
        
        bars = plt.bar(classes, f1_scores, color='orange', alpha=0.7)
        plt.title('Triplet Network: F1-score по классам')
        plt.ylabel('F1-Score')
        plt.ylim(0, 1)
        
        for bar, f1, support in zip(bars, f1_scores, supports):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{f1:.3f}\n(n={support})', ha='center', va='bottom', fontsize=8)
    
    # 4. Сравнение распределения классов
    plt.subplot(2, 2, 4)
    true_labels = list(classical_results.values())[0]['true_labels']
    unique, counts = np.unique(true_labels, return_counts=True)
    
    plt.pie(counts, labels=[f'{u}\n(n={c})' for u, c in zip(unique, counts)], 
            autopct='%1.1f%%', startangle=90)
    plt.title('Распределение классов в тестовой выборке')
    
    plt.tight_layout()
    plt.savefig('final_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()




# -------------------------
# 6) main
# -------------------------
# def main():
#     print("=== Сравнение: Triplet Network vs классические методы (LBP/SVM, GLCM/RF) ===")
#     try:
#         triplet_model, embedding_network, triplet_history, (x_test, y_test), (x_train, y_train) = train_triplet_network()
#         classical_results, label_encoder = train_classical_methods(x_train, y_train, x_test, y_test)
#         plot_comparison_results(triplet_history, classical_results)
#         save_models(triplet_model, embedding_network, classical_results)
#         test_triplet_network(embedding_network, x_test, y_test, num_tests=8)

#         print("\nИтоги (классические методы):")
#         for m, r in classical_results.items():
#             print(f"  {m}: {r['accuracy']:.4f}")
#         print("Готово.")
#     except Exception as e:
#         print(f"Ошибка в main(): {e}")
#         import traceback; traceback.print_exc()


def main():
    print("=== Сравнение: Triplet Network vs классические методы (LBP/SVM, GLCM/RF) ===")
    try:
        # Обучение моделей
        triplet_model, embedding_network, triplet_history, (x_test, y_test), (x_train, y_train) = train_triplet_network()
        classical_results, label_encoder = train_classical_methods(x_train, y_train, x_test, y_test)
        
        # Оценка Triplet Network
        triplet_accuracy = evaluate_triplet_network(embedding_network, x_test, y_test)
        
        # Дополнительные метрики для Triplet Network
        class_metrics = compute_precision_recall(embedding_network, x_test, y_test)
        
        # Оценка с разными порогами
        print("\n" + "="*50)
        for threshold in [0.05, 0.1, 0.15, 0.2]:
            evaluate_triplet_with_threshold(embedding_network, x_test, y_test, threshold)
            print("-" * 30)
        
        # Визуализация
        plot_final_comparison(triplet_accuracy, classical_results, class_metrics)
        
        # Сохранение моделей
        save_models(triplet_model, embedding_network, classical_results)
        
        # Тестирование
        test_triplet_network(embedding_network, x_test, y_test, num_tests=8)

        # Финальные результаты
        print("\n" + "="*60)
        print("ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ:")
        print("="*60)
        print(f"Triplet Network (1-NN): {triplet_accuracy:.4f}")
        for method, result in classical_results.items():
            print(f"{method}: {result['accuracy']:.4f}")
        
        # Сравнение эффективности
        print("\nСРАВНЕНИЕ:")
        best_classical = max([result['accuracy'] for result in classical_results.values()])
        if triplet_accuracy > best_classical:
            print("✅ Triplet Network показала лучшую точность!")
        elif triplet_accuracy < best_classical:
            print("❌ Классические методы показали лучшую точность")
        else:
            print("⚖️ Методы показали одинаковую точность")
            
        print("Готово.")
        
    except Exception as e:
        print(f"Ошибка в main(): {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
