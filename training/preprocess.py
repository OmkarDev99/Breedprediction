import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

DATASET_PATH = "dataset"
IMG_SIZE = 128

data = []
labels = []

breeds = ["Boxer", "Bulldog", "German_Shepherd", "Labrador"]

for breed in breeds:
    folder_path = os.path.join(DATASET_PATH, breed)

    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)

        try:
            img = cv2.imread(img_path)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = img / 255.0   # normalize
            data.append(img)
            labels.append(breed)
        except:
            print("Skipped image:", img_path)

data = np.array(data)
labels = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

print("Total images:", len(data))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
