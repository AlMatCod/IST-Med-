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

Version: 1.3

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

# --- SETTINGS ---
MODEL_PATH = "model_best.pth"  
IMG_SIZE = 256                     
device = "cuda" if torch.cuda.is_available() else "cpu"

model = None
classes = None
model_loaded = threading.Event()

def load_model():
    """Load model in background thread."""
    global model, classes
    try:
        if not Path(MODEL_PATH).exists():
            raise FileNotFoundError(f"File {MODEL_PATH} not found!")
            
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

# Start background model loading
threading.Thread(target=load_model, daemon=True).start()

# --- MODEL TRANSFORMS ---
tf_predict = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- GREEN SPECTRUM CONVERSION ---
def convert_to_green(img_path, save_path):
    """
    Converted X-ray format:
    1. Grayscale conversion.
    2. Histogram contrast enhancement.
    3. Soft green color tint application while maintaining structure.
    """
    try:
        img = Image.open(img_path)
        
        gray = ImageOps.grayscale(img)
        
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Contrast(gray)
        gray = enhancer.enhance(1.2)
        
        width, height = gray.size
        green_img = Image.new('RGB', (width, height))
        
        gray_data = list(gray.getdata())
        new_data = []
        
        for pixel in gray_data:
            r = int(pixel * 0.15)
            g = pixel
            b = int(pixel * 0.15)
            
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
        self.title("IST-Med - AI Diagnostics")
        self.geometry("1100x650")
        self.resizable(False, False)

        # Main frame
        self.main_frame = ctk.CTkFrame(self)
        self.main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        # Left panel
        self.left_frame = ctk.CTkFrame(self.main_frame, width=320)
        self.left_frame.pack(side="left", fill="y", padx=(0,10), pady=5)

        # Right panel (Logs)
        self.right_frame = ctk.CTkFrame(self.main_frame)
        self.right_frame.pack(side="right", fill="both", expand=True, pady=5)

        # Logo
        try:
            pil_img = Image.open("logo.png")
            ctk_img = ctk.CTkImage(pil_img, size=(105, 100))
            self.logo_image = ctk_img
            self.logo_label = ctk.CTkLabel(self.left_frame, image=self.logo_image, text="")
        except Exception:
            self.logo_label = ctk.CTkLabel(self.left_frame, text="IST-MED", font=("Arial", 20, "bold"))
        self.logo_label.pack(pady=10)

        # Header
        self.header = ctk.CTkLabel(self.left_frame, text="Control Panel", font=("Arial", 16))
        self.header.pack(pady=(0,15))

        # Buttons
        self.folder_btn = ctk.CTkButton(self.left_frame, text="📁 Select Folder", width=280, height=40, command=self.choose_folder)
        self.folder_btn.pack(pady=(0,10))

        self.convert_btn = ctk.CTkButton(
            self.left_frame, 
            text="Convert to Green Spectrum", 
            width=280, 
            height=40, 
            fg_color="#2E8B57",
            hover_color="#3CB371",
            command=self.run_convert
        )
        self.convert_btn.pack(pady=(0,10))

        self.check_btn = ctk.CTkButton(self.left_frame, text="🔍 Check Images", width=280, height=40, command=self.run_check)
        self.check_btn.pack(pady=(0,20))

        self.folder_label = ctk.CTkLabel(self.left_frame, text="No folder selected", wraplength=280, font=("Arial", 10))
        self.folder_label.pack(pady=(0,20))

        # News
        self.news_label = ctk.CTkLabel(self.left_frame, text="IST Ecosystems News:", font=("Arial", 14))
        self.news_label.pack(pady=(10,5))

        self.news_box = ctk.CTkTextbox(self.left_frame, width=280, height=200)
        self.news_box.pack(pady=(0,10))
        self.news_box.configure(state="disabled", font=("Arial", 10), wrap="word")
        self.load_news()

        # Logs on the right
        self.log_box = ctk.CTkTextbox(self.right_frame)
        self.log_box.pack(side="left", fill="both", expand=True)

        self.scrollbar = Scrollbar(self.right_frame, command=self.log_box.yview)
        self.scrollbar.pack(side="right", fill="y")
        self.log_box.configure(yscrollcommand=self.scrollbar.set, state="disabled", font=("Consolas", 11))

        self.folder_path = None

       # Startup message
        logo_art = (
            "      █████  █████████  ███████████   ███ ██████   ██████              █████ ███         ████      ████████ \n"
            "     ░░███  ███░░░░░███░█░░░███░░░█  ███ ░░██████ ██████              ░░███ ░░███       ░░███     ███░░░░███\n"
            "      ░███ ░███    ░░░ ░   ░███  ░  ███   ░███░█████░███   ██████   ███████  ░░███       ░███    ░░░    ░███\n"
            "      ░███ ░░█████████     ░███    ░███   ░███░░███ ░███  ███░░███ ███░░███   ░███       ░███       ██████░ \n"
            "      ░███  ░░░░░░░░███    ░███    ░███   ░███ ░░░  ░███ ░███████ ░███ ░███   ░███       ░███      ░░░░░░███\n"
            "      ░███  ███    ░███    ░███    ░░███  ░███      ░███ ░███░░░  ░███ ░███   ███        ░███     ███   ░███\n"
            "      █████░░█████████     █████    ░░███ █████     █████░░██████ ░░████████ ██░         █████ ██░░████████ \n"
            "     ░░░░░  ░░░░░░░░░     ░░░░░      ░░░ ░░░░░     ░░░░░  ░░░░░░   ░░░░░░░░ ░░░         ░░░░░ ░░  ░░░░░░░░  "
        )
        self.log(logo_art)
        self.log("-" * 75)  # Разделительная линия для красоты
        self.log("IST-MED VERSION 1.3 by IST Ecosystems")
        self.log("Status: Waiting for model to load...")
        self.log("Model loaded successfully")

    def choose_folder(self):
        path = filedialog.askdirectory()
        if path:
            self.folder_path = Path(path)
            self.folder_label.configure(text=f"Selected:\n{self.folder_path.name}", font=("Arial", 10, "bold"))
            self.log(f"✅ Folder selected: {self.folder_path}")

    def log(self, text):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def run_convert(self):
        if not self.folder_path:
            messagebox.showerror("Error", "Please select an image folder first!")
            return
        
        threading.Thread(target=self.convert_images_task, daemon=True).start()

    def convert_images_task(self):
        self.log("\n⏳ Starting image conversion...")
        files = list(self.folder_path.glob("*.*"))
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = [f for f in files if f.suffix.lower() in valid_exts]
        
        if not images:
            self.log("⚠️ No images found!")
            return

        output_dir = self.folder_path / "converted_images"
        output_dir.mkdir(exist_ok=True)
        self.log(f"📂 Output directory: {output_dir}")

        count = 0
        for img_path in images:
            try:
                save_name = f"green_{img_path.name}"
                save_path = output_dir / save_name
                
                if convert_to_green(img_path, save_path):
                    count += 1
                    self.log(f"✅ Processed: {img_path.name}")
                else:
                    self.log(f"❌ Error processing: {img_path.name}")
            except Exception as e:
                self.log(f"❌ Failed: {img_path.name} - {e}")
        
        self.log(f"\n Done! Converted {count} of {len(images)} images.")
        self.log(f" Tip: Select the 'converted_images' folder and click 'Check Images'.")
        
        self.folder_path = output_dir
        self.folder_label.configure(text=f"Auto-selected:\n{self.folder_path.name}", font=("Arial", 10, "bold"), text_color="#2E8B57")

    def run_check(self):
        if not self.folder_path:
            messagebox.showerror("Error", "Select a folder!")
            return
        threading.Thread(target=self.check_folder, daemon=True).start()

    def check_folder(self):
        files = list(self.folder_path.glob("*.*"))
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        images = [f for f in files if f.suffix.lower() in valid_exts]

        if not images:
            self.log("⚠️ No images in folder!")
            return

        if not model_loaded.is_set():
            self.log("⏳ Loading model... Please wait.")
            model_loaded.wait(timeout=60)

        if model is None:
            self.log("❌ ERROR: Model failed to load! Check .pth file.")
            return

        self.log(f"\n🔬 Starting analysis ({len(images)} files)...")
        self.log(f"Classes: {classes}\n")

        for img_path in images:
            try:
                img = Image.open(img_path).convert("RGB")
                
                x = tf_predict(img).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    out = model(x)
                    prob = torch.softmax(out, dim=1)[0].cpu().numpy()
                
                top_idx = prob.argmax()
                confidence = prob[top_idx] * 100
                diagnosis = classes[top_idx]
                
                color = "✅" if confidence > 85 else "⚠️"
                self.log(f"{color} {img_path.name:<25} | {diagnosis:<15} ({confidence:.1f}%)")
                
            except Exception as e:
                self.log(f"❌ {img_path.name:<25} | ERROR: {e}")
        
        self.log("\n🏁 Analysis completed.")

    def load_news(self):
        news_items = [
            "27.11.2026: Welcome IST(Med) 1.3 & KIMEP AI Conference 2026!",
            "18.10.2026: #34 team ready for the Post-Tech Hackathon!",
            "16.09.2026: Statement on IST-Med rights & transition to new C++ image analyzer (IST-One A).",
            "06.08.2026: IST Technologies officially rebranded to IST Ecosystems.",
            "17.07.2026: Introduced IST-One — custom AI written from scratch in C++ ",
            "07.06.2026: IST-Med published on GitHub as an open-source project.",
            "19.03.2026: New neural network for X-ray analysis announced."
        ]
        self.news_box.configure(state="normal")
        self.news_box.delete("1.0", "end")
        for item in news_items:
            self.news_box.insert("end", "• " + item + "\n\n")
        self.news_box.configure(state="disabled")

if __name__ == "__main__":
    app = App()
    app.mainloop()

