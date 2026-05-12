import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("✅ Script has started...")

# Label mapping
label_dict = {"glioma": 0, "meningioma": 1, "pituitary": 2, 'notumor': 3
}
reverse_label_dict = {v: k for k, v in label_dict.items()}

# Paths
train_path = r"C:\\Users\\DELL\\Desktop\\final\\Brain Tumor data\\Training"
test_path = r"C:\\Users\\DELL\\Desktop\\final\\Brain Tumor data\\Testing"

def load_images(folder):
    print(f"➡ Loading images from: {folder}")
    data = []
    labels = []
    for tumor_type in os.listdir(folder):
        subfolder = os.path.join(folder, tumor_type)
        if not os.path.isdir(subfolder):
            continue
        for file in os.listdir(subfolder):
            img_path = os.path.join(subfolder, file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"⚠ Could not load image: {img_path}")
                continue
            img = cv2.resize(img, (100, 100))
            data.append(img.flatten())
            labels.append(label_dict[tumor_type])
    print(f"✅ Loaded {len(data)} images from {folder}")
    return np.array(data), np.array(labels)

# Load data
print("➡ Loading training data...")
train_data, train_labels = load_images(train_path)

print("➡ Loading testing data...")
test_data, test_labels = load_images(test_path)

# Build classifier
print("➡ Training model...")
model = KNeighborsClassifier(n_neighbors=3)
model.fit(train_data, train_labels)
print("✅ Model training done.")

# Predict
print("➡ Predicting...")
predicted_labels = model.predict(test_data)
accuracy = accuracy_score(test_labels, predicted_labels) * 100

# Most frequent prediction
unique, counts = np.unique(predicted_labels, return_counts=True)
most_common = unique[np.argmax(counts)]
most_common_type = reverse_label_dict[most_common]

# Save report
print("➡ Saving report...")
with open("tumor_prediction_report.txt", "w") as report:
    report.write("Tumor Prediction Report\n")
    report.write("=========================\n")
    report.write(f"Total Test Images: {len(test_labels)}\n")
    report.write(f"Correct Predictions: {np.sum(predicted_labels == test_labels)}\n")
    report.write(f"Prediction Accuracy: {accuracy:.2f}%\n")
    report.write(f"Most Likely Tumor Type: {most_common_type.capitalize()}\n")
print(" All done. Report saved as tumor_prediction_report.txt")