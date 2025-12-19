import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
import cv2
import os
import re
from datetime import datetime

# -------------------------
# Triplet Loss функция (должна быть такой же как при обучении)
# -------------------------
def triplet_loss(alpha=0.2):
    def loss(y_true, y_pred):
        anchor, positive, negative = y_pred[:, :128], y_pred[:, 128:256], y_pred[:, 256:]
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        basic_loss = pos_dist - neg_dist + alpha
        return tf.reduce_mean(tf.maximum(basic_loss, 0.0))
    return loss

# -------------------------
# Классификатор дефектов
# -------------------------
class SteelDefectClassifier:
    def __init__(self, model_path='triplet_surface_defect_model.h5', embedding_path='surface_defect_embedding_network.h5'):
        self.model = None
        self.embedding_model = None
        self.reference_images = {}
        self.reference_embeddings = {}
        self.class_names = []
        self.reference_filenames = {}
        
        # Загрузка моделей
        self.load_models(model_path, embedding_path)
        
        # Загрузка референсных изображений
        self.load_reference_data('model/train')
        
    def load_models(self, model_path, embedding_path):
        """Загрузка triplet и embedding моделей"""
        try:
            # Загрузка triplet модели
            print(f"Загрузка Triplet модели из {model_path}...")
            self.model = tf.keras.models.load_model(
                model_path,
                custom_objects={'loss': triplet_loss(alpha=0.2)},
                compile=False
            )
            print("✅ Triplet модель успешно загружена")
            
            # Загрузка embedding модели
            print(f"Загрузка Embedding модели из {embedding_path}...")
            self.embedding_model = tf.keras.models.load_model(embedding_path, compile=False)
            print("✅ Embedding модель успешно загружена")
            
        except Exception as e:
            print(f"❌ Ошибка загрузки моделей: {e}")
            raise
    
    def extract_defect_class(self, filename):
        """Извлечение класса дефекта из имени файла"""
        match = re.match(r'^([a-zA-Z]+)_', filename)
        if match:
            return match.group(1).lower()
        return "unknown"
    
    def load_reference_data(self, data_path):
        """Загрузка референсных изображений для каждого класса"""
        if not os.path.exists(data_path):
            # Попробовать найти альтернативные пути
            alternatives = ['../model/train', './model/train', 'train', '../train']
            for alt in alternatives:
                if os.path.exists(alt):
                    data_path = alt
                    break
        
        print(f"Загрузка референсных данных из: {data_path}")
        
        # Собираем все изображения
        image_files = [f for f in os.listdir(data_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        if not image_files:
            print("⚠️ Референсные изображения не найдены!")
            return
        
        # Группируем изображения по классам
        for img_file in image_files:
            class_name = self.extract_defect_class(img_file)
            img_path = os.path.join(data_path, img_file)
            
            # Загружаем изображение
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (200, 200))
            img = img.astype('float32') / 255.0
            
            # Добавляем в словарь
            if class_name not in self.reference_images:
                self.reference_images[class_name] = []
                self.reference_filenames[class_name] = []
            self.reference_images[class_name].append(img)
            self.reference_filenames[class_name].append(img_file)
        
        # Извлекаем эмбеддинги для всех референсных изображений
        self.extract_reference_embeddings()
        
        self.class_names = list(self.reference_images.keys())
        print(f"✅ Загружено {len(self.class_names)} классов: {self.class_names}")
        print(f"Всего референсных изображений: {sum(len(imgs) for imgs in self.reference_images.values())}")
    
    def extract_reference_embeddings(self):
        """Извлечение эмбеддингов для всех референсных изображений"""
        print("Извлечение эмбеддингов референсных изображений...")
        
        for class_name, images in self.reference_images.items():
            images_array = np.array(images)
            embeddings = self.embedding_model.predict(images_array, verbose=0)
            self.reference_embeddings[class_name] = embeddings
        
        print("✅ Эмбеддинги референсных изображений готовы")
    
    def preprocess_image(self, image_path):
        """Предобработка изображения для классификации"""
        # Загрузка изображения
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")
        
        # Сохраняем оригинал для отображения
        original = img.copy()
        
        # Преобразование для модели
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (200, 200))
        img = img.astype('float32') / 255.0
        
        return original, img
    
    def classify_defect(self, image_path):
        """Классификация дефекта на изображении"""
        try:
            # Предобработка изображения
            original_img, processed_img = self.preprocess_image(image_path)
            
            # Извлечение эмбеддинга
            img_array = np.expand_dims(processed_img, axis=0)
            query_embedding = self.embedding_model.predict(img_array, verbose=0)[0]
            
            # Поиск ближайших соседей среди референсных эмбеддингов
            best_class = None
            min_distance = float('inf')
            distances = {}

            closest_references = {}
            
            for class_name, embeddings in self.reference_embeddings.items():
                # Вычисляем минимальное расстояние до всех эмбеддингов класса
                class_distances = np.linalg.norm(embeddings - query_embedding, axis=1)
                min_class_distance = np.min(class_distances)
                distances[class_name] = min_class_distance
                
                closest_idx = np.argmin(class_distances)
                closest_references[class_name] = {
                    'idx': closest_idx,
                    'distance': min_class_distance,
                    'filename': self.reference_filenames[class_name][closest_idx]
                }

                # Обновляем лучший класс
                if min_class_distance < min_distance:
                    min_distance = min_class_distance
                    best_class = class_name
            
            # Преобразование расстояний в уверенности (softmax по обратным расстояниям)
            inv_distances = {k: 1/(v + 1e-10) for k, v in distances.items()}
            total_inv = sum(inv_distances.values())
            confidences = {k: v/total_inv for k, v in inv_distances.items()}
            
            # Сортируем по уверенности
            sorted_confidences = sorted(confidences.items(), key=lambda x: x[1], reverse=True)
            
            # Форматируем результаты
            top_predictions = []
            for class_name, confidence in sorted_confidences[:3]:  # Топ-3 предсказания
                top_predictions.append({
                    'class': class_name,
                    'confidence': float(confidence * 100),
                    'distance': float(distances[class_name]),
                    'closest_reference': closest_references[class_name]
                })
            
            return {
                'original_image': original_img,
                'processed_image': processed_img,
                'predicted_class': best_class,
                'confidence': float(confidences[best_class] * 100),
                'all_predictions': top_predictions,
                'distances': distances,
                'closest_references': closest_references,
                'closest_ref_for_predicted': closest_references[best_class]
            }
            
        except Exception as e:
            print(f"Ошибка при классификации: {e}")
            return None

# -------------------------
# Графический интерфейс
# -------------------------
class DefectClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Классификатор дефектов стальной поверхности")
        self.root.geometry("1200x750")
        
        # Инициализация классификатора
        self.classifier = None
        self.current_image = None
        self.current_result = None
        self.reference_window = None
        
        # Стиль
        self.setup_styles()
        
        # Создание интерфейса
        self.create_widgets()
        
        # Загрузка модели при запуске
        self.load_model_on_startup()
    
    def setup_styles(self):
        """Настройка стилей для интерфейса"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Цветовая схема
        self.colors = {
            'bg': '#f0f0f0',
            'frame_bg': '#ffffff',
            'primary': '#2c3e50',
            'secondary': '#3498db',
            'success': '#27ae60',
            'warning': '#f39c12',
            'danger': '#e74c3c',
            'text': '#2c3e50'
        }
        
        self.root.configure(bg=self.colors['bg'])
    
    def create_widgets(self):
        """Создание виджетов интерфейса"""
        # Главный контейнер
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Настройка grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # Заголовок
        title_label = ttk.Label(
            main_frame, 
            text="🔍 Классификатор дефектов стальной поверхности",
            font=('Arial', 16, 'bold'),
            foreground=self.colors['primary']
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Панель управления
        control_frame = ttk.LabelFrame(main_frame, text="Управление", padding="10")
        control_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Кнопка загрузки модели
        ttk.Button(
            control_frame,
            text="Загрузить модель",
            command=self.load_model,
            width=20
        ).pack(side=tk.LEFT, padx=5)
        
        # Кнопка загрузки изображения
        ttk.Button(
            control_frame,
            text="Загрузить изображение",
            command=self.load_image,
            width=30
        ).pack(side=tk.LEFT, padx=5)
        
        # Кнопка классификации
        self.classify_btn = ttk.Button(
            control_frame,
            text="Классифицировать",
            command=self.classify_image,
            state=tk.DISABLED,
            width=20
        )
        self.classify_btn.pack(side=tk.LEFT, padx=5)

        self.show_refs_btn = ttk.Button(
            control_frame,
            text="Показать эталоны",
            command=self.show_reference_images,
            state=tk.DISABLED,
            width=20
        )
        self.show_refs_btn.pack(side=tk.LEFT, padx=5)
        
        # Статус модели
        self.model_status = ttk.Label(
            control_frame,
            text="Модель не загружена",
            foreground='red'
        )
        self.model_status.pack(side=tk.LEFT, padx=20)
        
        # Область изображения
        image_frame = ttk.LabelFrame(main_frame, text="Изображение", padding="10")
        image_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)
        
        self.image_label = ttk.Label(image_frame, background='white')
        self.image_label.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Информация о файле
        self.file_info = ttk.Label(
            image_frame,
            text="Файл не выбран",
            font=('Arial', 9)
        )
        self.file_info.grid(row=1, column=0, pady=(5, 0))
        
        # Область результатов
        result_frame = ttk.LabelFrame(main_frame, text="Результаты классификации", padding="10")
        result_frame.grid(row=2, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        result_frame.columnconfigure(0, weight=1)
        
        # Основной результат
        self.result_label = ttk.Label(
            result_frame,
            text="Загрузите изображение и нажмите 'Классифицировать'",
            font=('Arial', 11),
            wraplength=300,
            justify=tk.CENTER
        )
        self.result_label.pack(pady=20)
        
        # Шкала уверенности
        self.confidence_frame = ttk.Frame(result_frame)
        self.confidence_frame.pack(fill=tk.X, pady=10)
        
        self.confidence_label = ttk.Label(self.confidence_frame, text="Уверенность: 0%")
        self.confidence_label.pack()
        
        self.confidence_bar = ttk.Progressbar(
            self.confidence_frame,
            length=300,
            mode='determinate'
        )
        self.confidence_bar.pack(pady=5)
        
        # Детальные предсказания
        ttk.Label(
            result_frame,
            text="Топ-3 предсказания:",
            font=('Arial', 10, 'bold')
        ).pack(anchor=tk.W, pady=(20, 5))
        
        self.predictions_text = tk.Text(
            result_frame,
            height=8,
            width=35,
            font=('Courier', 9),
            state=tk.DISABLED
        )
        self.predictions_text.pack(fill=tk.BOTH, expand=True)
        
        # Статистика
        stats_frame = ttk.Frame(result_frame)
        stats_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.stats_label = ttk.Label(
            stats_frame,
            text="",
            font=('Arial', 9),
            justify=tk.LEFT
        )
        self.stats_label.pack(anchor=tk.W)

    
    def show_reference_images(self):
        """Показывает ближайшие эталоны для каждого класса"""
        if not self.current_result or not self.classifier:
            messagebox.showinfo("Информация", "Сначала выполните классификацию изображения")
            return
        
        predicted_class = self.current_result['predicted_class']
        
        # Создаем новое окно
        self.reference_window = tk.Toplevel(self.root)
        self.reference_window.title(f"Ближайшие эталоны для каждого класса")
        self.reference_window.geometry("800x400")
        
        # Заголовок
        title = ttk.Label(
            self.reference_window,
            text=f"Ближайшие эталоны для сравнения",
            font=('Arial', 12, 'bold'),
            foreground=self.colors['primary']
        )
        title.pack(pady=10)
        
        # Контейнер для эталонов
        main_frame = ttk.Frame(self.reference_window)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 1. Эталон для ПРЕДСКАЗАННОГО класса (основной)
        predicted_frame = ttk.LabelFrame(main_frame, 
            text=f"ПРЕДСКАЗАННЫЙ КЛАСС: {predicted_class.upper()} (уверенность: {self.current_result['confidence']:.1f}%)",
            padding=10)
        predicted_frame.pack(fill=tk.X, pady=5)
        
        closest_ref = self.current_result['closest_ref_for_predicted']
        ref_img = self.classifier.reference_images[predicted_class][closest_ref['idx']]
        
        # Преобразуем изображение для отображения
        ref_img_display = (ref_img * 255).astype(np.uint8)
        img_pil = Image.fromarray(ref_img_display)
        img_pil.thumbnail((150, 150))
        
        photo = ImageTk.PhotoImage(img_pil)
        img_label = tk.Label(predicted_frame, image=photo)
        img_label.image = photo
        img_label.pack(side=tk.LEFT, padx=10)
        
        info_text = (f"Файл: {closest_ref['filename']}\n"
                    f"Расстояние: {closest_ref['distance']:.4f}\n"
                    f"Индекс в базе: {closest_ref['idx']}\n\n"
                    f"★ На основе этого эталона\nсистема сделала вывод")
        
        info_label = ttk.Label(predicted_frame, text=info_text, font=('Arial', 9))
        info_label.pack(side=tk.LEFT, padx=10)
        
        # 2. Эталоны для АЛЬТЕРНАТИВНЫХ классов
        if len(self.current_result['all_predictions']) > 1:
            alt_frame = ttk.LabelFrame(main_frame, 
                text="АЛЬТЕРНАТИВНЫЕ КЛАССЫ (система также рассматривала)",
                padding=10)
            alt_frame.pack(fill=tk.X, pady=10)
            
            alt_classes = [p for p in self.current_result['all_predictions'] 
                        if p['class'] != predicted_class][:2]  # берем 2 альтернативы
            
            for alt in alt_classes:
                class_frame = ttk.Frame(alt_frame)
                class_frame.pack(fill=tk.X, pady=5)
                
                ref_info = alt['closest_reference']
                ref_img = self.classifier.reference_images[alt['class']][ref_info['idx']]
                
                # Изображение эталона
                ref_img_display = (ref_img * 255).astype(np.uint8)
                img_pil = Image.fromarray(ref_img_display)
                img_pil.thumbnail((100, 100))
                
                photo = ImageTk.PhotoImage(img_pil)
                img_label = tk.Label(class_frame, image=photo)
                img_label.image = photo
                img_label.pack(side=tk.LEFT, padx=10)
                
                # Информация
                info_text = (f"Класс: {alt['class'].upper()}\n"
                            f"Уверенность: {alt['confidence']:.1f}%\n"
                            f"Расстояние: {alt['distance']:.4f}\n"
                            f"Файл: {ref_info['filename'][:20]}...")
                
                info_label = ttk.Label(class_frame, text=info_text, font=('Arial', 9))
                info_label.pack(side=tk.LEFT, padx=10)


    def show_other_classes_references(self):
        """Показывает ближайшие эталоны из других классов"""
        if not self.current_result:
            return
        
        other_window = tk.Toplevel(self.root)
        other_window.title("Ближайшие эталоны других классов")
        other_window.geometry("700x300")
        
        title = ttk.Label(
            other_window,
            text="Ближайшие эталоны из других классов (Топ-2 альтернативы)",
            font=('Arial', 11, 'bold')
        )
        title.pack(pady=10)
        
        # Берем топ-2 альтернативных класса
        alternative_classes = [p for p in self.current_result['all_predictions'] 
                             if p['class'] != self.current_result['predicted_class']][:2]
        
        for idx, alt in enumerate(alternative_classes):
            class_frame = ttk.LabelFrame(other_window, text=f"Класс: {alt['class'].upper()} (уверенность: {alt['confidence']:.1f}%)")
            class_frame.pack(fill=tk.X, padx=10, pady=5)
            
            ref_info = alt['closest_reference']
            
            info_text = f"Расстояние: {alt['distance']:.3f}\nФайл эталона: {ref_info['filename']}"
            
            info_label = ttk.Label(
                class_frame,
                text=info_text,
                font=('Arial', 9),
                justify=tk.LEFT
            )
            info_label.pack(side=tk.LEFT, padx=10, pady=5)
            
            # Показываем изображение эталона
            ref_img = self.classifier.reference_images[alt['class']][ref_info['idx']]
            ref_img_display = (ref_img * 255).astype(np.uint8)
            img_pil = Image.fromarray(ref_img_display)
            img_pil.thumbnail((80, 80))
            
            photo = ImageTk.PhotoImage(img_pil)
            img_label = tk.Label(class_frame, image=photo)
            img_label.image = photo
            img_label.pack(side=tk.RIGHT, padx=10)

    
    def load_model_on_startup(self):
        """Попытка автоматической загрузки модели при запуске"""
        model_paths = [
            'triplet_surface_defect_model.h5',
            '../triplet_surface_defect_model.h5',
            './model/triplet_surface_defect_model.h5'
        ]
        
        embedding_paths = [
            'surface_defect_embedding_network.h5',
            '../surface_defect_embedding_network.h5',
            './model/surface_defect_embedding_network.h5'
        ]
        
        for model_path, embedding_path in zip(model_paths, embedding_paths):
            if os.path.exists(model_path) and os.path.exists(embedding_path):
                try:
                    self.classifier = SteelDefectClassifier(model_path, embedding_path)
                    self.model_status.config(text=f"✅ Модель загружена: {len(self.classifier.class_names)} классов", foreground='green')
                    return
                except:
                    continue
        
        messagebox.showwarning(
            "Модель не найдена",
            "Не удалось автоматически загрузить модель.\n"
            "Пожалуйста, загрузите модель вручную."
        )
    
    def load_model(self):
        """Загрузка модели через диалоговое окно"""
        model_path = filedialog.askopenfilename(
            title="Выберите файл Triplet модели",
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if not model_path:
            return
        
        embedding_path = filedialog.askopenfilename(
            title="Выберите файл Embedding модели",
            filetypes=[("H5 files", "*.h5"), ("All files", "*.*")]
        )
        
        if not embedding_path:
            return
        
        try:
            self.classifier = SteelDefectClassifier(model_path, embedding_path)
            self.model_status.config(
                text=f"✅ Модель загружена: {len(self.classifier.class_names)} классов",
                foreground='green'
            )
            messagebox.showinfo("Успех", f"Модель успешно загружена!\nКлассы: {', '.join(self.classifier.class_names)}")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить модель:\n{str(e)}")
    
    def load_image(self):
        """Загрузка изображения для классификации"""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение дефекта",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp"),
                ("Все файлы", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            # Загружаем и отображаем изображение
            image = Image.open(file_path)
            
            # Определяем максимальный размер для отображения
            max_size = (400, 400)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            # Конвертируем для tkinter
            photo = ImageTk.PhotoImage(image)
            self.image_label.config(image=photo)
            self.image_label.image = photo  # Сохраняем ссылку
            
            # Сохраняем путь к файлу
            self.current_image_path = file_path
            
            # Обновляем информацию о файле
            file_name = os.path.basename(file_path)
            file_size = os.path.getsize(file_path) / 1024  # KB
            self.file_info.config(
                text=f"Файл: {file_name}\nРазмер: {file_size:.1f} KB\nПуть: {file_path[:50]}..."
            )
            
            # Активируем кнопку классификации
            self.classify_btn.config(state=tk.NORMAL if self.classifier else tk.DISABLED)
            self.show_refs_btn.config(state=tk.DISABLED)
            
            # Сбрасываем результаты
            self.clear_results()
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить изображение:\n{str(e)}")
    
    def classify_image(self):
        """Классификация загруженного изображения"""
        if not hasattr(self, 'current_image_path'):
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение!")
            return
        
        if not self.classifier:
            messagebox.showwarning("Нет модели", "Сначала загрузите модель!")
            return
        
        try:
            # Показываем индикатор загрузки
            self.result_label.config(text="Классификация...")
            self.root.update()
            
            # Классификация
            result = self.classifier.classify_defect(self.current_image_path)
            
            if not result:
                messagebox.showerror("Ошибка", "Не удалось классифицировать изображение")
                return
            
            self.current_result = result
            
            # Обновляем интерфейс с результатами
            self.update_results(result)

            self.show_refs_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при классификации:\n{str(e)}")
    
    def update_results(self, result):
        """Обновление интерфейса с результатами классификации"""
        # Основной результат
        pred_text = f"Класс дефекта: {result['predicted_class'].upper()}"
        self.result_label.config(
            text=pred_text,
            font=('Arial', 12, 'bold'),
            foreground=self.colors['success']
        )
        
        # Уверенность
        confidence = result['confidence']
        self.confidence_label.config(text=f"Уверенность: {confidence:.1f}%")
        self.confidence_bar['value'] = confidence
        
        # Цвет шкалы в зависимости от уверенности
        if confidence > 70:
            self.confidence_bar.configure(style='green.Horizontal.TProgressbar')
        elif confidence > 40:
            self.confidence_bar.configure(style='yellow.Horizontal.TProgressbar')
        else:
            self.confidence_bar.configure(style='red.Horizontal.TProgressbar')
        
        # Создаем стили для прогресс-бара
        style = ttk.Style()
        style.configure('green.Horizontal.TProgressbar', background='green')
        style.configure('yellow.Horizontal.TProgressbar', background='orange')
        style.configure('red.Horizontal.TProgressbar', background='red')
        
        # Топ-3 предсказания
        self.predictions_text.config(state=tk.NORMAL)
        self.predictions_text.delete(1.0, tk.END)
        
        for i, pred in enumerate(result['all_predictions']):
            color = 'green' if i == 0 else ('orange' if i == 1 else 'red')
            stars = "★" * int(pred['confidence'] / 20)
            
            ref_filename = pred['closest_reference']['filename'][:20]

            self.predictions_text.insert(tk.END, 
                f"{i+1}. {pred['class'].upper():<15} {pred['confidence']:5.1f}%\n"
                f"    Расстояние: {pred['distance']:.4f}\n"
                f"    {stars}\n\n"
            )
            
            # Раскрашиваем строки
            start = f"{i*4 + 1}.0"
            end = f"{i*4 + 1}.end"
            self.predictions_text.tag_add(f"color{i}", start, end)
            self.predictions_text.tag_config(f"color{i}", foreground=color)
        
        self.predictions_text.config(state=tk.DISABLED)
        
        # Статистика
        stats_text = (f"Всего классов: {len(self.classifier.class_names)}\n"
                     f"Референсных изображений: {sum(len(imgs) for imgs in self.classifier.reference_images.values())}\n"
                     f"Время: {datetime.now().strftime('%H:%M:%S')}")
        self.stats_label.config(text=stats_text)
    
    def clear_results(self):
        """Очистка результатов"""
        self.result_label.config(
            text="Загрузите изображение и нажмите 'Классифицировать'",
            font=('Arial', 11),
            foreground='black'
        )
        self.confidence_label.config(text="Уверенность: 0%")
        self.confidence_bar['value'] = 0

        self.show_refs_btn.config(state=tk.DISABLED)
        
        self.predictions_text.config(state=tk.NORMAL)
        self.predictions_text.delete(1.0, tk.END)
        self.predictions_text.config(state=tk.DISABLED)
        
        self.stats_label.config(text="")
    
    def run(self):
        """Запуск приложения"""
        self.root.mainloop()

# -------------------------
# Точка входа
# -------------------------
if __name__ == "__main__":
    # Проверка наличия необходимых библиотек
    try:
        import tensorflow as tf
        import cv2
        from PIL import Image, ImageTk
    except ImportError as e:
        print(f"Ошибка: Не установлены необходимые библиотеки: {e}")
        print("Установите их командой: pip install tensorflow opencv-python pillow")
        exit(1)
    
    # Создание и запуск приложения
    root = tk.Tk()
    app = DefectClassifierApp(root)
    app.run()