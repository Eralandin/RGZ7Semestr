# evaluate_models_cv.py
import tensorflow as tf
from keras import backend as K
import numpy as np
import matplotlib.pyplot as plt
import random
import os
import cv2
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from skimage import feature as skfeature
from skimage.feature.texture import graycomatrix, graycoprops
import re
import joblib
import seaborn as sns
from tabulate import tabulate

# -------------------------
# Настройка устройства
# -------------------------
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
    print(f"Загрузка Embedding модели из {embedding_path}...")
    try:
        embedding_model = tf.keras.models.load_model(embedding_path, compile=False)
        print("✅ Embedding модель успешно загружена")
        return embedding_model
    except Exception as e:
        print(f"❌ Ошибка загрузки Embedding модели: {e}")
        return None

def load_classical_models():
    models_dict = {}
    try:
        models_dict['LBP_SVM'] = joblib.load('lbp_svm_model.pkl')
        print("✅ LBP+SVM модель загружена")
    except:
        print("❌ LBP+SVM модель не найдена")
    
    try:
        models_dict['GLCM_SVM'] = joblib.load('glcm_svm_model.pkl')
        print("✅ GLCM+SVM модель загружена")
    except:
        print("❌ GLCM+SVM модель не найдена - будет создана новая")
    
    return models_dict

# -------------------------
# 3) Функции для классических методов
# -------------------------
def extract_lbp_features(images, num_points=24, radius=8):
    lbp_features = []
    for image in images:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) if image.ndim == 3 else (image * 255).astype(np.uint8)
        lbp = skfeature.local_binary_pattern(gray, num_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, num_points + 3), range=(0, num_points + 2))
        hist = hist.astype('float32')
        hist /= (hist.sum() + 1e-7)
        lbp_features.append(hist)
    return np.array(lbp_features)

def extract_glcm_features(images, distances=[1, 3, 5], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    glcm_features = []
    for image in images:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) if image.ndim == 3 else (image * 255).astype(np.uint8)
        glcm = graycomatrix(gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
        feature_vector = []
        for prop in properties:
            feature_vector.extend(graycoprops(glcm, prop).ravel())
        glcm_features.append(feature_vector)
    return np.array(glcm_features)

def train_glcm_svm(x_train, y_train):
    print("Обучение GLCM+SVM модели...")
    glcm_train = extract_glcm_features(x_train)
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    svm_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42, probability=True)
    svm_model.fit(glcm_train, y_train_encoded)
    joblib.dump(svm_model, 'glcm_svm_model.pkl')
    print("✅ GLCM+SVM модель обучена и сохранена")
    return svm_model, le

# -------------------------
# 4) Метрики Triplet Network
# -------------------------
def evaluate_triplet_accuracy(embedding_model, x_test, y_test):
    test_embeddings = embedding_model.predict(x_test, verbose=0)
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    class_names = le.classes_
    correct = 0
    total = len(x_test)
    predictions = []
    for i in range(total):
        query_embedding = test_embeddings[i]
        distances = np.linalg.norm(test_embeddings - query_embedding, axis=1)
        distances[i] = float('inf')
        nearest_idx = np.argmin(distances)
        nearest_label = y_test_encoded[nearest_idx]
        predictions.append(nearest_label)
        if y_test_encoded[i] == nearest_label:
            correct += 1
    accuracy = correct / total
    return accuracy, np.array(predictions), np.array(y_test_encoded), class_names

def compute_triplet_metrics(y_true, y_pred, class_names):
    return classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

# -------------------------
# 5) Метрики классических методов
# -------------------------
def evaluate_classical_models(classical_models, x_train, y_train, x_test, y_test):
    results = {}
    le = LabelEncoder()
    y_test_encoded = le.fit_transform(y_test)
    class_names = le.classes_
    
    # LBP+SVM
    if 'LBP_SVM' in classical_models:
        lbp_test = extract_lbp_features(x_test)
        svm_pred = classical_models['LBP_SVM'].predict(lbp_test)
        svm_report = classification_report(y_test_encoded, svm_pred, target_names=class_names, output_dict=True)
        results['LBP_SVM'] = {'accuracy': accuracy_score(y_test_encoded, svm_pred), 'predictions': svm_pred, 'true_labels': y_test_encoded, 'report': svm_report, 'class_names': class_names}
    
    # GLCM+SVM
    if 'GLCM_SVM' in classical_models:
        glcm_test = extract_glcm_features(x_test)
        glcm_pred = classical_models['GLCM_SVM'].predict(glcm_test)
        glcm_report = classification_report(y_test_encoded, glcm_pred, target_names=class_names, output_dict=True)
        results['GLCM_SVM'] = {'accuracy': accuracy_score(y_test_encoded, glcm_pred), 'predictions': glcm_pred, 'true_labels': y_test_encoded, 'report': glcm_report, 'class_names': class_names}
    else:
        glcm_svm_model, glcm_le = train_glcm_svm(x_train, y_train)
        glcm_test = extract_glcm_features(x_test)
        glcm_pred = glcm_svm_model.predict(glcm_test)
        glcm_report = classification_report(y_test_encoded, glcm_pred, target_names=class_names, output_dict=True)
        results['GLCM_SVM'] = {'accuracy': accuracy_score(y_test_encoded, glcm_pred), 'predictions': glcm_pred, 'true_labels': y_test_encoded, 'report': glcm_report, 'class_names': class_names}
    
    return results

# -------------------------
# 6) Cross-Validation
# -------------------------
def cross_validate_models(x_data, y_data, embedding_model=None, classical_models=None, n_splits=5):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Списки для метрик
    triplet_metrics = {'accuracy': [], 'precision': [], 'recall': []}
    classical_metrics = {method: {'accuracy': [], 'precision': [], 'recall': []} for method in classical_models} if classical_models else {}
    
    le_full = LabelEncoder()
    y_encoded_full = le_full.fit_transform(y_data)
    class_names = le_full.classes_
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(x_data, y_encoded_full), 1):
        print(f"\n=== Fold {fold}/{n_splits} ===")
        x_train, x_test = x_data[train_idx], x_data[test_idx]
        y_train, y_test = y_data[train_idx], y_data[test_idx]
        y_test_encoded = le_full.transform(y_test)
        
        # --- Triplet Network ---
        if embedding_model:
            acc, y_pred, y_true, _ = evaluate_triplet_accuracy(embedding_model, x_test, y_test)
            report = classification_report(y_true, y_pred, output_dict=True)
            triplet_metrics['accuracy'].append(acc)
            triplet_metrics['precision'].append(report['macro avg']['precision'])
            triplet_metrics['recall'].append(report['macro avg']['recall'])
        
        # --- Классические методы ---
        if classical_models:
            results = evaluate_classical_models(classical_models, x_train, y_train, x_test, y_test)
            for method, res in results.items():
                classical_metrics[method]['accuracy'].append(res['accuracy'])
                classical_metrics[method]['precision'].append(res['report']['macro avg']['precision'])
                classical_metrics[method]['recall'].append(res['report']['macro avg']['recall'])
    
    # Усредняем метрики
    def avg(lst):
        return np.mean(lst) if lst else None
    
    avg_triplet_metrics = {k: avg(v) for k, v in triplet_metrics.items()} if embedding_model else None
    avg_classical_metrics = {method: {k: avg(v) for k, v in met.items()} for method, met in classical_metrics.items()} if classical_models else None
    
    # Создание таблицы
    headers = ["Метрика", "Triplet", "LBP/SVM", "GLCM/SVM"]
    table_data = []
    for metric in ['accuracy', 'precision', 'recall']:
        row = [metric.capitalize()]
        row.append(f"{avg_triplet_metrics[metric]:.4f}" if avg_triplet_metrics else "-")
        row.append(f"{avg_classical_metrics['LBP_SVM'][metric]:.4f}" if 'LBP_SVM' in avg_classical_metrics else "-")
        row.append(f"{avg_classical_metrics['GLCM_SVM'][metric]:.4f}" if 'GLCM_SVM' in avg_classical_metrics else "-")
        table_data.append(row)
    
    print("\n=== CROSS-VALIDATION METRICS TABLE ===")
    print(tabulate(table_data, headers=headers, tablefmt="grid", stralign="center"))
    
    return avg_triplet_metrics, avg_classical_metrics

# -------------------------
# 7) Main
# -------------------------
def main():
    print("=== КРОСС-ВАЛИДАЦИЯ МОДЕЛЕЙ ===")
    x_data, y_data = load_neu_surface_defect_data('model/train')
    embedding_model = load_embedding_model()
    classical_models = load_classical_models()
    
    cross_validate_models(x_data, y_data, embedding_model, classical_models, n_splits=5)

if __name__ == "__main__":
    main()
