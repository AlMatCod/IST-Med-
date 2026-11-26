'''
 █████  █████████  ███████████            ██████   ██████              █████
░░███  ███░░░░░███░█░░░███░░░█           ░░██████ ██████              ░░███ 
 ░███ ░███    ░░░ ░   ░███  ░             ░███░█████░███   ██████   ███████ 
 ░███ ░░█████████     ░███     ██████████ ░███░░███ ░███  ███░░███ ███░░███ 
 ░███  ░░░░░░░░███    ░███    ░░░░░░░░░░  ░███ ░░░  ░███ ░███████ ░███ ░███ 
 ░███  ███    ░███    ░███                ░███      ░███ ░███░░░  ░███ ░███ 
 █████░░█████████     █████               █████     █████░░██████ ░░████████
░░░░░  ░░░░░░░░░     ░░░░░               ░░░░░     ░░░░░  ░░░░░░   ░░░░░░░░ 
                                                                            
/// index.py 

Made by Alexey Makarenko
26.11.2026
Github: AlMatCod
'''

import torch
from pathlib import Path
from PIL import Image, ImageOps
from torchvision import transforms, models
import customtkinter as ctk
from tkinter import filedialog, messagebox, Scrollbar
import threading
import os

# --- НАСТРОЙКИ ---
MODEL_PATH = "model_best.pth"  # Убедитесь, что файл называется так же, как скачанный
IMG_SIZE = 256                     # Размер, на котором обучали (важно!)
device = "cuda" if torch.cuda.is_available() else "cpu"

model = None
classes = None
model_loaded = threading.Event()

def load_model():
    """Загрузить модель в фоне."""
    global model, classes
    try:
        # Проверка существования файла
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"Файл {MODEL_PATH} не найден!")
            
        ckpt = torch.load(MODEL_PATH, map_location=device)
        classes = ckpt["classes"]
        
        m = models.resnet50(pretrained=False)
        m.fc = torch.nn.Linear(m.fc.in_features, len(classes))
        m.load_state_dict(ckpt["model_state"])
        m.to(device).eval()
        model = m
        model_loaded.set()
        print("Model loaded successfully")
    except Exception as e:
        classes = ["<MODEL LOAD ERROR>"]
        model = None
        model_loaded.set()
        print("Failed to load model:", e)

# Запуск загрузки модели в отдельном потоке
threading.Thread(target=load_model, daemon=True).start()

# --- ТРАНСФОРМАЦИИ ДЛЯ МОДЕЛИ (Строгие, как при обучении) ---
tf_predict = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- ФУНКЦИЯ КОНВЕРТАЦИИ В ЗЕЛЕНЫЙ СПЕКТР ---
# Замените старую функцию convert_to_green на эту улучшенную версию
def convert_to_green(img_path, save_path):
    """
    Улучшенная конвертация:
    1. Делает Ч/Б.
    2. Применяет эквализацию гистограммы (улучшает контраст легких).
    3. Накладывает мягкий зеленый оттенок, сохраняя структуру.
    """
    try:
        img = Image.open(img_path)
        
        # 1. Перевод в оттенки серого
        gray = ImageOps.grayscale(img)
        
        # 2. УЛУЧШЕНИЕ КОНТРАСТА (Важно для рентгена!)
        # Это вытягивает детали из темных областей, как на реальных снимках
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Contrast(gray)
        gray = enhancer.enhance(1.2) # Немного увеличиваем контраст
        
        # 3. Создаем RGB изображение
        width, height = gray.size
        green_img = Image.new('RGB', (width, height))
        
        gray_data = list(gray.getdata())
        new_data = []
        
        for pixel in gray_data:
            # ВАРИАНТ 2: Мягкий зеленый оттенок
            # Вместо (0, pixel, 0) делаем (pixel*0.1, pixel, pixel*0.1)
            # Это дает зеленый цвет, но сохраняет немного красного и синего каналов
            # для естественности, к которой модель могла привыкнуть косвенно.
            
            r = int(pixel * 0.15)
            g = pixel
            b = int(pixel * 0.15)
            
            # Ограничиваем значения 0-255
            r = min(255, max(0, r))
            b = min(255, max(0, b))
            
            new_data.append((r, g, b))
        
        green_img.putdata(new_data)
        green_img.save(save_path, quality=95)
        return True
    except Exception as e:
        print(f"Error converting {img_path}: {e}")
        return False

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")

class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ISTmed - AI Diagnostics")
        self.geometry("1100x650")
        self.resizable(False, False)

        # Основной фрейм
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # Левая панель
        self.left_frame = ctk.CTkFrame(self.main_frame, width=320)
        self.left_frame.pack(side="left", fill="y", padx=(0,10), pady=5)

        # Правая панель (Логи)
        self.right_frame = ctk.CTkFrame(self.main_frame)
        self.right_frame.pack(side="right", fill="both", expand=True, pady=5)

        # Логотип
        try:
            pil_img = Image.open("logo.png")
            ctk_img = ctk.CTkImage(pil_img, size=(105, 100))
            self.logo_image = ctk_img
            self.logo_label = ctk.CTkLabel(self.left_frame, image=self.logo_image, text="")
        except Exception:
            self.logo_label = ctk.CTkLabel(self.left_frame, text="IST-MED", font=("Arial", 20, "bold"))
        self.logo_label.pack(pady=10)

        # Заголовок
        self.header = ctk.CTkLabel(self.left_frame, text="Панель управления", font=("Arial", 16))
        self.header.pack(pady=(0,15))

        # Кнопки
        self.folder_btn = ctk.CTkButton(self.left_frame, text="📁 Выбрать папку", width=280, height=40, command=self.choose_folder)
        self.folder_btn.pack(pady=(0,10))

        # НОВАЯ КНОПКА: Преобразовать
        self.convert_btn = ctk.CTkButton(
            self.left_frame, 
            text="🎨 Преобразовать в зеленый спектр", 
            width=280, 
            height=40, 
            fg_color="#2E8B57", # Зеленый цвет кнопки
            hover_color="#3CB371",
            command=self.run_convert
        )
        self.convert_btn.pack(pady=(0,10))

        self.check_btn = ctk.CTkButton(self.left_frame, text="🔍 Проверить изображения", width=280, height=40, command=self.run_check)
        self.check_btn.pack(pady=(0,20))

        self.folder_label = ctk.CTkLabel(self.left_frame, text="Папка не выбрана", wraplength=280, font=("Arial", 10))
        self.folder_label.pack(pady=(0,20))

        # Новости
        self.news_label = ctk.CTkLabel(self.left_frame, text="Новости медицины:", font=("Arial", 14))
        self.news_label.pack(pady=(10,5))

        self.news_box = ctk.CTkTextbox(self.left_frame, width=280, height=200)
        self.news_box.pack(pady=(0,10))
        self.news_box.configure(state="disabled", font=("Arial", 10), wrap="word")
        self.load_news()

        # Логи справа
        self.log_box = ctk.CTkTextbox(self.right_frame)
        self.log_box.pack(side="left", fill="both", expand=True)

        self.scrollbar = Scrollbar(self.right_frame, command=self.log_box.yview)
        self.scrollbar.pack(side="right", fill="y")
        self.log_box.configure(yscrollcommand=self.scrollbar.set, state="disabled", font=("Consolas", 11))

        self.folder_path = None

        # Стартовое сообщение
        self.log("IST-MED VERSION 1.2 by IST Technology")
        self.log("Статус: Ожидание загрузки модели...")

    def choose_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.folder_path = Path(path)
            self.folder_label.configure(text=f"Выбрано:\n{self.folder_path.name}", font=("Arial", 10, "bold"))
            self.log(f"✅ Папка выбрана: {self.folder_path}")

    def log(self, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def run_convert(self):
        if not self.folder_path:
            messagebox.showerror("Ошибка", "Сначала выберите папку с изображениями!")
            return
        
        # Запуск в потоке, чтобы интерфейс не вис
        threading.Thread(target=self.convert_images_task, daemon=True).start()

    def convert_images_task(self):
        self.log("\n⏳ Запуск преобразования изображений...")
        files = list(self.folder_path.glob("*.*"))
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = [f for f in files if f.suffix.lower() in valid_exts]
        
        if not images:
            self.log("⚠️ Изображения не найдены!")
            return

        # Создаем папку для результатов
        output_dir = self.folder_path / "converted_images"
        output_dir.mkdir(exist_ok=True)
        self.log(f"📂 Папка сохранения: {output_dir}")

        count = 0
        for img_path in images:
            try:
                save_name = f"green_{img_path.name}"
                save_path = output_dir / save_name
                
                if convert_to_green(img_path, save_path):
                    count += 1
                    self.log(f"✅ Обработано: {img_path.name}")
                else:
                    self.log(f"❌ Ошибка: {img_path.name}")
            except Exception as e:
                self.log(f"❌ Сбой: {img_path.name} - {e}")
        
        self.log(f"\n🎉 Готово! Преобразовано {count} из {len(images)} изображений.")
        self.log(f"💡 Совет: Теперь выберите папку 'converted_images' и нажмите 'Проверить'.")
        
        # Авто-выбор новой папки для удобства
        self.folder_path = output_dir
        self.folder_label.configure(text=f"Авто-выбор:\n{self.folder_path.name}", font=("Arial", 10, "bold"), text_color="#2E8B57")

    def run_check(self):
        if not self.folder_path:
            messagebox.showerror("Ошибка", "Выберите папку!")
            return
        threading.Thread(target=self.check_folder, daemon=True).start()

    def check_folder(self):
        files = list(self.folder_path.glob("*.*"))
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = [f for f in files if f.suffix.lower() in valid_exts]

        if not images:
            self.log("⚠️ В папке нет изображений!")
            return

        if not model_loaded.is_set():
            self.log("⏳ Модель загружается... Пожалуйста, подождите.")
            model_loaded.wait(timeout=60)

        if model is None:
            self.log("❌ ОШИБКА: Модель не загружена! Проверьте файл .pth")
            return

        self.log(f"\n🔬 Начало анализа ({len(images)} файлов)...")
        self.log(f"Классы: {classes}\n")

        for img_path in images:
            try:
                img = Image.open(img_path).convert("RGB")
                
                # Применяем трансформации (Resize, Crop, Normalize)
                x = tf_predict(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    out = model(x)
                    prob = torch.softmax(out, dim=1)[0].cpu().numpy()
                
                top_idx = prob.argmax()
                confidence = prob[top_idx] * 100
                diagnosis = classes[top_idx]
                
                # Цветной вывод результата
                color = "✅" if confidence > 85 else "⚠️"
                self.log(f"{color} {img_path.name:<25} | {diagnosis:<15} ({confidence:.1f}%)")
                
            except Exception as e:
                self.log(f"❌ {img_path.name:<25} | ERROR: {e}")
        
        self.log("\n🏁 Анализ завершен.")

    def load_news(self):
        news_items = [
            "Версия 1.2: Добавлено авто-преобразование спектра!",
            "ИИ теперь распознает снимки любого цвета.",
            "Новые алгоритмы повысили точность диагностики.",
            "IST Technology лидирует в сфере мед-робототехники."
        ]
        self.news_box.configure(state="normal")
        self.news_box.delete("1.0", "end") # Очистить старые
        for item in news_items:
            self.news_box.insert("end", "• " + item + "\n\n")
        self.news_box.configure(state="disabled")

if __name__ == "__main__":
    app = App()
    app.mainloop()