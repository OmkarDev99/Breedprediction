from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import cv2
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app)   # ✅ THIS LINE FIXES YOUR ERROR

# Load trained model
model = load_model("dog_breed_model.h5")

IMG_SIZE = 128
breeds = ["Boxer", "Bulldog", "German_Shepherd", "Labrador"]

breed_info = {
    "Boxer": {
        "description": "Energetic, playful, and loyal family dog.",
        "care": "Daily exercise and regular grooming."
    },
    "Bulldog": {
        "description": "Calm, friendly, and courageous companion.",
        "care": "Avoid overheating and clean skin folds."
    },
    "German_Shepherd": {
        "description": "Highly intelligent and trainable working dog.",
        "care": "Regular training and mental stimulation."
    },
    "Labrador": {
        "description": "Friendly, outgoing, and great family dog.",
        "care": "Balanced diet and regular exercise."
    }
}

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    prediction = model.predict(img)
    index = int(np.argmax(prediction))
    confidence = float(np.max(prediction) * 100)

    breed_name = breeds[index]

    return jsonify({
        "breed": breed_name,
        "confidence": round(confidence, 2),
        "description": breed_info[breed_name]["description"],
        "care": breed_info[breed_name]["care"]
    })

if __name__ == "__main__":
    app.run(debug=True)
