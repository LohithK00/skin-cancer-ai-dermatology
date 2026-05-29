from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
CORS(app)

# Load model
model = tf.keras.models.load_model('skin_cancer_model.h5')

# Class labels
classes = {
    0: 'Actinic Keratoses',
    1: 'Basal Cell Carcinoma',
    2: 'Benign Keratosis',
    3: 'Dermatofibroma',
    4: 'Melanoma',
    5: 'Melanocytic Nevi',
    6: 'Vascular Lesions'
}

def prepare_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route('/')
def home():
    return "Skin Cancer Detection API Running"

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'})

    file = request.files['image']

    image = Image.open(file).convert('RGB')
    processed_image = prepare_image(image)

    prediction = model.predict(processed_image)

    predicted_class = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100

    result = {
        'prediction': classes[predicted_class],
        'confidence': round(confidence, 2)
    }

    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True)