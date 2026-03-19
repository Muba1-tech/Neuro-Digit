import os
import base64
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from tensorflow import keras

app = Flask(__name__)

# Global model variable
MODEL = None
MODEL_PATH = 'model/digit_recognizer.keras'

def load_ai_model():
    global MODEL
    if os.path.exists(MODEL_PATH):
        try:
            MODEL = keras.models.load_model(MODEL_PATH)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print("Warning: Model not found. Please run train_model.py first.")

load_ai_model()

def process_image(base64_string):
    """Decodes base64, cleans transparency, and standardizes to 28x28 MNIST format."""
    # Remove header if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
        
    image_bytes = base64.b64decode(base64_string)
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(image_array, cv2.IMREAD_UNCHANGED)

    # Handle transparent background (convert transparent to white)
    if len(img.shape) == 3 and img.shape[2] == 4:
        alpha_channel = img[:, :, 3]
        rgb_channels = img[:, :, :3]
        white_background = np.ones_like(rgb_channels, dtype=np.uint8) * 255
        alpha_factor = alpha_channel[:, :, np.newaxis].astype(np.float32) / 255.0
        alpha_factor = np.concatenate((alpha_factor, alpha_factor, alpha_factor), axis=2)
        img = rgb_channels.astype(np.float32) * alpha_factor + white_background.astype(np.float32) * (1 - alpha_factor)
        img = img.astype(np.uint8)

    # Convert to Grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Invert colors to match MNIST (white digit, black background)
    if np.mean(gray) > 127:
        gray = cv2.bitwise_not(gray)

    # Thresholding to solidify the strokes
    _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY)

    # Find bounding box to center the digit (similar to MNIST preprocessing)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        # Add padding
        padding = 10
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(thresh.shape[1] - x, w + 2 * padding)
        h = min(thresh.shape[0] - y, h + 2 * padding)
        cropped = thresh[y:y+h, x:x+w]
        resized = cv2.resize(cropped, (20, 20), interpolation=cv2.INTER_AREA)
        
        # Place the 20x20 image inside a 28x28 black canvas
        final_img = np.zeros((28, 28), dtype=np.uint8)
        start_x = (28 - 20) // 2
        start_y = (28 - 20) // 2
        final_img[start_y:start_y+20, start_x:start_x+20] = resized
    else:
        final_img = cv2.resize(thresh, (28, 28), interpolation=cv2.INTER_AREA)

    # Normalize
    normalized = final_img / 255.0
    return np.reshape(normalized, (1, 28, 28, 1))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    if MODEL is None:
        return jsonify({'error': 'AI Model not loaded on server.'}), 500

    try:
        data = request.get_json()
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400

        image_data = data['image']
        processed_img = process_image(image_data)

        # Make prediction
        predictions = MODEL.predict(processed_img)[0]
        top_prediction = int(np.argmax(predictions))
        confidence = float(np.max(predictions))

        # Format confidence array for Chart.js
        conf_array = [float(p) for p in predictions]

        return jsonify({
            'prediction': top_prediction,
            'confidence': confidence,
            'probabilities': conf_array
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
