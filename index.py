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
from PIL import Image
from torchvision import transforms, models
import customtkinter as ctk
from tkinter import filedialog, messagebox, Scrollbar
import threading
import requests

MODEL_PATH = "model_best.pth"
IMG_SIZE = 224

device = "cuda" if torch.cuda.is_available() else "cpu"


model = None
classes = None
model_loaded = threading.Event()

def load_model():
    """Загрузить модель в фоне. Устанавливает model и classes и флаг model_loaded."""
    global model, classes
    try:
        ckpt = torch.load(MODEL_PATH, map_location=device)
        classes = ckpt["classes"]
        m = models.resnet50(pretrained=False)
        m.fc = torch.nn.Linear(m.fc.in_features, len(classes))
        m.load_state_dict(ckpt["model_state"])
        m.to(device).eval()
        model = m
        model_loaded.set()
        print("Model loaded")
    except Exception as e:
        
        classes = ["<MODEL LOAD ERROR>"]
        model = None
        model_loaded.set()
        print("Failed to load model:", e)

# старт загрузки модели 
threading.Thread(target=load_model, daemon=True).start()

tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("ISTmed")
        self.geometry("1000x600")
        self.resizable(False, False)

        # Основной фрейм: слева — панель, справа — логи
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.left_frame = ctk.CTkFrame(self.main_frame, width=300)
        self.left_frame.pack(side="left", fill="y", padx=(0,10), pady=5)

        self.right_frame = ctk.CTkFrame(self.main_frame)
        self.right_frame.pack(side="right", fill="both", expand=True, pady=5)

      
        try:
            pil_img = Image.open("logo.png")
            ctk_img = ctk.CTkImage(pil_img, size=(105, 100))
            self.logo_image = ctk_img  # сохранить ссылку
            self.logo_label = ctk.CTkLabel(self.left_frame, image=self.logo_image, text="")
        except Exception:
            self.logo_label = ctk.CTkLabel(self.left_frame, text="Лого отсутствует", font=("Arial", 16))
        self.logo_label.pack(pady=10)

        # Заголовок
        self.header = ctk.CTkLabel(self.left_frame, text="Меню", font=("Arial", 18))
        self.header.pack(pady=(0,10))

        # Кнопки
        self.folder_btn = ctk.CTkButton(self.left_frame, text="Выбрать папку", width=250, height=40, command=self.choose_folder)
        self.folder_btn.pack(pady=(0,10))

        self.check_btn = ctk.CTkButton(self.left_frame, text="Проверить изображения", width=250, height=40, command=self.run_check)
        self.check_btn.pack(pady=(0,20))

        self.folder_label = ctk.CTkLabel(self.left_frame, text="Папка не выбрана", wraplength=280)
        self.folder_label.pack(pady=(0,20))

        # Новости
        self.news_label = ctk.CTkLabel(self.left_frame, text="Новости медицины:", font=("Arial", 16))
        self.news_label.pack(pady=(10,5))

        self.news_box = ctk.CTkTextbox(self.left_frame, width=280, height=250)
        self.news_box.pack(pady=(0,10))
        self.news_box.configure(state="disabled", font=("Arial", 11), wrap="word")
        self.load_news()

        # Логи справа
        self.log_box = ctk.CTkTextbox(self.right_frame, width=650, height=650)
        self.log_box.pack(side="left", fill="both", expand=True)

        self.scrollbar = Scrollbar(self.right_frame, command=self.log_box.yview)
        self.scrollbar.pack(side="right", fill="y")
        self.log_box.configure(yscrollcommand=self.scrollbar.set, state="disabled", font=("Courier", 11))

        self.folder_path = None

        # показать в логе, что модель загружается 
        if not model_loaded.is_set():
            self.log("IST-MED VERSION 1.2 by IST Technology")
            self.log("  ")
            self.log("Модель загружается в фоне...")

    def choose_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.folder_path = Path(path)
            self.folder_label.configure(text=str(self.folder_path))

    def log(self, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def run_check(self):
        if not self.folder_path:
            messagebox.showerror("Ошибка", "Выберите папку!")
            return
        threading.Thread(target=self.check_folder, daemon=True).start()

    def check_folder(self):
        files = list(self.folder_path.glob("*.*"))
        if not files:
            self.log("Папка пуста!")
            return

        # Ждём модель
        if not model_loaded.is_set():
            self.log("Модель ещё подгружается — ждём (до 60 с)...")
            model_loaded.wait(timeout=60)

        if model is None:
            self.log("Модель не загружена или произошла ошибка при загрузке.")
            return

        self.log(f"Классы модели: {classes}\nПроверяю изображения...\n")
        for img_path in files:
            try:
                img = Image.open(img_path).convert("RGB")
                x = tf(img).unsqueeze(0).to(device)
                with torch.no_grad():
                    out = model(x)
                    prob = torch.softmax(out, dim=1)[0].cpu().numpy()
                top = prob.argmax()
                self.log(f"{img_path.name:<25} → {classes[top]} ({prob[top]*100:.1f}%)")
            except Exception as e:
                self.log(f"{img_path.name:<25} → ERROR: {e}")

    def load_news(self):
        # Новости
        news_items = [
            "Запущен IST-Med 1.2!",
            "Новая вакцина против гриппа показала высокую эффективность.",
            "Искусственный интеллект помогает диагностировать редкие заболевания.",
            "Ведущие клиники мира тестируют инновационные методы терапии рака.",
            "Роботы-хирурги все чаще применяются в сложных операциях.",
            "Телемедицина растет: онлайн-консультации становятся популярнее."
        ]
        self.news_box.configure(state="normal")
        for item in news_items:
            self.news_box.insert("end", "• " + item + "\n\n")
        self.news_box.configure(state="disabled")


if __name__ == "__main__":
    app = App()
    app.mainloop()
