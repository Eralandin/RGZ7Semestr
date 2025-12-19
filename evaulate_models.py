# evaluate_models.py
import tensorflow as tf
from keras import layers, models
from keras import backend as K
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage import feature as skfeature
from skimage.feature.texture import graycomatrix, graycoprops
import re
import joblib
import seaborn as sns
from sklearn.manifold import TSNE
import pandas as pd

# Настройка устройства
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        strategy = tf.distribute.MirroredStrategy()
    except RuntimeError as e:
        print(e)
        strategy = tf.distribute.get_strategy()
else:
    strategy = tf.distribute.get_strategy()
    print("Используется CPU")

# -------------------------
# 1) Загрузка данных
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
        alternatives = ['../model/train', './model/train', 'train', '../train']
        for alt in alternatives:
            if os.path.exists(alt):
                data_path = alt
                print(f"Найдена папка с данными: {data_path}")
                break
        else:
            raise ValueError(f"Папка {data_path} не существует!")
    
    print(f"Загрузка данных из: {data_path}")
    image_files = [f for f in os.listdir(data_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    if not image_files:
        raise ValueError("Не найдено изображений в указанной папке!")
    
    for img_file in image_files:
        img_path = os.path.join(data_path, img_file)
        cls = extract_defect_class(img_file)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (200, 200))
        img = img.astype('float32') / 255.0
        images.append(img)
        labels.append(cls)
    
    print(f"Успешно загружено {len(images)} изображений. Классы: {set(labels)}")
    return np.array(images), np.array(labels)

# -------------------------
# 2) Загрузка моделей
# -------------------------
def triplet_loss(alpha=0.2):
    def loss(y_true, y_pred):
        anchor, positive, negative = y_pred[:, :128], y_pred[:, 128:256], y_pred[:, 256:]
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        basic_loss = pos_dist - neg_dist + alpha
        return tf.reduce_mean(tf.maximum(basic_loss, 0.0))
    return loss

def load_triplet_model(triplet_path='triplet_surface_defect_model.h5'):
    """Загрузка обученной Triplet модели"""
    print(f"Загрузка Triplet модели из {triplet_path}...")
    
    try:
        triplet_model = tf.keras.models.load_model(
            triplet_path,
            custom_objects={'loss': triplet_loss(alpha=0.2)},
            compile=False
        )
        print("✅ Triplet модель успешно загружена")
        return triplet_model
    except Exception as e:
        print(f"❌ Ошибка загрузки Triplet модели: {e}")
        return None

def load_embedding_model(embedding_path='surface_defect_embedding_network.h5'):
    """Загрузка embedding сети"""
    print(f"Загрузка Embedding модели из {embedding_path}...")
    
    try:
        embedding_model = tf.keras.models.load_model(embedding_path, compile=False)
        print("✅ Embedding модель успешно загружена")
        return embedding_model
    except Exception as e:
        print(f"❌ Ошибка загрузки Embedding модели: {e}")
        return None

def load_classical_models():
    """Загрузка классических моделей"""
    models_dict = {}
    
    try:
        models_dict['LBP_SVM'] = joblib.load('lbp_svm_model.pkl')
        print("✅ LBP+SVM модель загружена")
    except:
        print("❌ LBP+SVM модель не найдена")
    
    try:
        models_dict['GLCM_RF'] = joblib.load('glcm_rf_model.pkl')
        print("✅ GLCM+RandomForest модель загружена")
    except:
        print("❌ GLCM+RandomForest модель не найдена")
    
    return models_dict

# -------------------------
# 3) Функции для классических методов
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
        glcm = graycomatrix(gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
        feature_vector = []
        for prop in properties:
            feature = graycoprops(glcm, prop)
            feature_vector.extend(feature.ravel())
        glcm_features.append(feature_vector)
    return np.array(glcm_features)

# -------------------------
# 4) Метрики для Triplet Network
# -------------------------
def evaluate_triplet_accuracy(embedding_model, x_test, y_test):
    """Оценка точности Triplet Network методом ближайшего соседа"""
    print("\n=== ОЦЕНКА TRIPLET NETWORK ===")
    
    # Получаем эмбеддинги
    test_embeddings = embedding_model.predict(x_test, verbose=0)
    
    # Кодируем метки
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    class_names = le.classes_
    
    correct = 0
    total = len(x_test)
    predictions = []
    true_labels = []
    
    for i in range(total):
        query_embedding = test_embeddings[i]
        query_label = y_test_encoded[i]
        
        # Вычисляем расстояния
        distances = np.linalg.norm(test_embeddings - query_embedding, axis=1)
        distances[i] = float('inf')
        
        # Находим ближайшего соседа
        nearest_idx = np.argmin(distances)
        nearest_label = y_test_encoded[nearest_idx]
        predictions.append(nearest_label)
        true_labels.append(query_label)
        
        if query_label == nearest_label:
            correct += 1
    
    accuracy = correct / total
    
    print(f"Точность (1-NN): {accuracy:.4f}")
    print(f"Правильно: {correct}/{total}")
    
    return accuracy, np.array(predictions), np.array(true_labels), class_names

def evaluate_triplet_with_thresholds(embedding_model, x_test, y_test):
    """Оценка точности с разными порогами расстояния"""
    print("\n--- Оценка с порогами расстояния ---")
    
    test_embeddings = embedding_model.predict(x_test, verbose=0)
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
    
    for threshold in thresholds:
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
            
            if nearest_distance < threshold:
                total_predictions += 1
                if query_label == nearest_label:
                    correct += 1
        
        if total_predictions > 0:
            accuracy = correct / total_predictions
            coverage = total_predictions / len(x_test)
            print(f"Порог {threshold}: Точность={accuracy:.4f}, Покрытие={coverage:.4f} ({total_predictions}/{len(x_test)})")
        else:
            print(f"Порог {threshold}: Нет предсказаний")

def compute_triplet_metrics(y_true, y_pred, class_names):
    """Вычисление precision, recall, F1 для Triplet Network"""
    print("\n--- Метрики по классам ---")
    
    # Classification report
    class_report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    return class_report

# -------------------------
# 5) Метрики для классических методов
# -------------------------
def evaluate_classical_models(classical_models, x_test, y_test):
    """Оценка классических моделей"""
    print("\n=== ОЦЕНКА КЛАССИЧЕСКИХ МЕТОДОВ ===")
    
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    class_names = le.classes_
    results = {}
    
    # LBP + SVM
    if 'LBP_SVM' in classical_models:
        print("\n--- LBP + SVM ---")
        lbp_test = extract_lbp_features(x_test)
        svm_pred = classical_models['LBP_SVM'].predict(lbp_test)
        svm_accuracy = accuracy_score(y_test_encoded, svm_pred)
        print(f"Точность: {svm_accuracy:.4f}")
        results['LBP_SVM'] = {
            'accuracy': svm_accuracy,
            'predictions': svm_pred,
            'true_labels': y_test_encoded,
            'class_names': class_names,
            'report': classification_report(y_test_encoded, svm_pred, target_names=class_names, output_dict=True)
        }
    
    # GLCM + RandomForest
    if 'GLCM_RF' in classical_models:
        print("\n--- GLCM + RandomForest ---")
        glcm_test = extract_glcm_features(x_test)
        rf_pred = classical_models['GLCM_RF'].predict(glcm_test)
        rf_accuracy = accuracy_score(y_test_encoded, rf_pred)
        print(f"Точность: {rf_accuracy:.4f}")
        results['GLCM_RF'] = {
            'accuracy': rf_accuracy,
            'predictions': rf_pred,
            'true_labels': y_test_encoded,
            'class_names': class_names,
            'report': classification_report(y_test_encoded, rf_pred, target_names=class_names, output_dict=True)
        }
    
    return results

# -------------------------
# 6) Визуализация результатов
# -------------------------
def plot_comparison(triplet_accuracy, classical_results, triplet_report, class_names):
    """Визуализация сравнения всех методов"""
    plt.figure(figsize=(20, 12))
    
    # 1. Сравнение точности
    plt.subplot(2, 3, 1)
    methods = ['Triplet Network']
    accuracies = [triplet_accuracy]
    
    for method, result in classical_results.items():
        methods.append(method)
        accuracies.append(result['accuracy'])
    
    colors = ['lightgreen', 'skyblue', 'lightcoral']
    bars = plt.bar(methods, accuracies, color=colors[:len(methods)])
    plt.title('Сравнение точности методов', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
    
    # 2. Precision-Recall для Triplet Network
    plt.subplot(2, 3, 2)
    if triplet_report and class_names is not None:
        precisions = [triplet_report[cls]['precision'] for cls in class_names]
        recalls = [triplet_report[cls]['recall'] for cls in class_names]
        
        x = np.arange(len(class_names))
        width = 0.35
        
        plt.bar(x - width/2, precisions, width, label='Precision', alpha=0.7)
        plt.bar(x + width/2, recalls, width, label='Recall', alpha=0.7)
        
        plt.xlabel('Классы')
        plt.ylabel('Score')
        plt.title('Triplet Network: Precision/Recall', fontweight='bold')
        plt.xticks(x, class_names, rotation=45)
        plt.legend()
        plt.ylim(0, 1)
    
    # 3. F1-score для Triplet Network
    plt.subplot(2, 3, 3)
    if triplet_report and class_names is not None:
        f1_scores = [triplet_report[cls]['f1-score'] for cls in class_names]
        supports = [triplet_report[cls]['support'] for cls in class_names]
        
        bars = plt.bar(class_names, f1_scores, color='orange', alpha=0.7)
        plt.title('Triplet Network: F1-Score', fontweight='bold')
        plt.ylabel('F1-Score')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        
        for bar, f1, support in zip(bars, f1_scores, supports):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{f1:.3f}', ha='center', va='bottom', fontsize=10)
    
    # 4. Confusion Matrix для лучшего классического метода
    plt.subplot(2, 3, 4)
    if classical_results:
        best_method = max(classical_results.items(), key=lambda x: x[1]['accuracy'])[0]
        cm = confusion_matrix(
            classical_results[best_method]['true_labels'], 
            classical_results[best_method]['predictions']
        )
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classical_results[best_method]['class_names'],
                   yticklabels=classical_results[best_method]['class_names'])
        plt.title(f'Confusion Matrix: {best_method}', fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
    
    # 5. Распределение классов
    plt.subplot(2, 3, 5)
    if classical_results:
        true_labels = classical_results[list(classical_results.keys())[0]]['true_labels']
        class_names_vis = classical_results[list(classical_results.keys())[0]]['class_names']
        unique, counts = np.unique(true_labels, return_counts=True)
        
        # Сопоставляем числовые метки с названиями классов
        class_labels = [class_names_vis[i] for i in unique]
        plt.pie(counts, labels=[f'{u}\n(n={c})' for u, c in zip(class_labels, counts)], 
                autopct='%1.1f%%', startangle=90)
        plt.title('Распределение классов', fontweight='bold')
    
    # 6. Сводка результатов
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    summary_text = "СВОДКА РЕЗУЛЬТАТОВ:\n\n"
    summary_text += f"Triplet Network: {triplet_accuracy:.4f}\n"
    
    for method, result in classical_results.items():
        summary_text += f"{method}: {result['accuracy']:.4f}\n"
    
    if classical_results:
        best_classical = max([result['accuracy'] for result in classical_results.values()])
        if triplet_accuracy > best_classical:
            summary_text += "\n✅ Triplet Network ЛУЧШЕ"
        elif triplet_accuracy < best_classical:
            summary_text += "\n❌ Классические методы ЛУЧШЕ"
        else:
            summary_text += "\n⚖️ Методы РАВНЫ"
    
    plt.text(0.1, 0.9, summary_text, fontsize=12, fontweight='bold', 
             verticalalignment='top', linespacing=1.5)
    
    plt.tight_layout()
    plt.savefig('model_comparison_results.png', dpi=300, bbox_inches='tight')
    plt.show()

# -------------------------
# 7) Главная функция
# -------------------------
def main():
    print("=== СНЯТИЕ МЕТРИК С ОБУЧЕННЫХ МОДЕЛЕЙ ===")
    
    # Загрузка данных
    print("\n1. Загрузка данных...")
    x_data, y_data = load_neu_surface_defect_data('model/train')
    x_train, x_test, y_train, y_test = train_test_split(
        x_data, y_data, test_size=0.9, random_state=42, stratify=y_data
    )
    print(f"Тестовая выборка: {len(x_test)} изображений")
    
    # Загрузка моделей
    print("\n2. Загрузка моделей...")
    embedding_model = load_embedding_model()
    classical_models = load_classical_models()
    
    # Оценка Triplet Network
    triplet_accuracy = 0
    triplet_report = None
    triplet_class_names = None
    
    if embedding_model:
        triplet_accuracy, triplet_pred, triplet_true, triplet_class_names = evaluate_triplet_accuracy(embedding_model, x_test, y_test)
        triplet_report = compute_triplet_metrics(triplet_true, triplet_pred, triplet_class_names)
        evaluate_triplet_with_thresholds(embedding_model, x_test, y_test)
    
    # Оценка классических методов
    classical_results = {}
    if classical_models:
        classical_results = evaluate_classical_models(classical_models, x_test, y_test)
    
    # Визуализация
    if embedding_model or classical_models:
        plot_comparison(triplet_accuracy, classical_results, triplet_report, triplet_class_names)
    
    # Финальный отчет
    print("\n" + "="*60)
    print("ФИНАЛЬНЫЙ ОТЧЕТ")
    print("="*60)
    
    if embedding_model:
        print(f"Triplet Network: {triplet_accuracy:.4f}")
    
    for method, result in classical_results.items():
        print(f"{method}: {result['accuracy']:.4f}")
    
    print("\nГотово! Все метрики сохранены в 'model_comparison_results.png'")

if __name__ == "__main__":
    main()