import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
from PIL import Image, ImageTk
import numpy as np
import cv2
from keras.models import load_model

# Load the trained model
model = load_model(r"C:\Users\DELL\Desktop\final\model\your_model.h5")  # <- Update this path
label_dict = {0: 'Glioma', 1: 'Meningioma', 2: 'Pituitary', 3: 'No Tumor'}

# Predict an image
def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (150, 150)) / 255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img)
    return label_dict[np.argmax(pred)]

# Upload and display image
def upload_image():
    file_path = filedialog.askopenfilename(title="Select MRI Image")
    if file_path:
        pred = predict_image(file_path)
        img = Image.open(file_path).resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)

        image_label.config(image=img_tk)
        image_label.image = img_tk
        result_label.config(text=f"Prediction: {pred}")

# Placeholder for future batch function
def batch_predict():
    folder = filedialog.askdirectory()
    if folder:
        messagebox.showinfo("Batch Prediction", f"Folder selected: {folder}\nFeature in progress!")

def show_about():
    messagebox.showinfo("About", "🧠 Brain Tumor Classifier GUI\nCreated with ♥ using OpenCV, Keras, and Tkinter\nBy Areej")

# Prompt dialog with options
def ask_user_action():
    choice = simpledialog.askstring(
        "Choose Action",
        "Options:\n- Upload Image\n- Batch Folder Prediction\n- About the App\n- Exit\n\nType your choice:"
    )
    if choice:
        choice = choice.lower()
        if "upload" in choice:
            upload_image()
        elif "batch" in choice:
            batch_predict()
        elif "about" in choice:
            show_about()
        elif "exit" in choice:
            root.destroy()
        else:
            messagebox.showwarning("Unknown Option", "That choice wasn't recognized. Please try again.")

# --- GUI Setup ---
root = tk.Tk()
root.title("Brain Tumor Classifier")
root.geometry("420x450")

btn_action = tk.Button(root, text="Choose Action", command=ask_user_action, font=("Arial", 12))
btn_action.pack(pady=10)

image_label = tk.Label(root)
image_label.pack()

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

# Launch the dialog on startup
root.after(100, ask_user_action)

root.mainloop()