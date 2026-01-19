import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("dog_breed_model.h5")

IMG_SIZE = 128
breeds = ["Boxer", "Bulldog", "German_Shepherd", "Labrador"]

# Give path of test image
image_path = "test.jpg"   # put a dog image in project folder

img = cv2.imread(image_path)
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img = img / 255.0
img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

prediction = model.predict(img)
predicted_class = np.argmax(prediction)

print("Predicted Breed:", breeds[predicted_class])
print("Confidence:", round(np.max(prediction) * 100, 2), "%")
