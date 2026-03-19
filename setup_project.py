import os

def bootstrap_project():
    print("🚀 Bootstrapping NeuroDigit Project...")

    # 1. Create Directories
    directories = [
        "model",
        "static/css",
        "static/js",
        "templates"
    ]
    
    for d in directories:
        os.makedirs(d, exist_ok=True)
        print(f"📁 Created folder: {d}/")

    # 2. Define File Contents
    files = {
        "requirements.txt": r'''Flask==3.0.0
tensorflow==2.15.0
opencv-python-headless==4.8.1.78
numpy==1.26.2
Pillow==10.1.0
matplotlib==3.8.2
Werkzeug==3.0.1''',

        "train_model.py": r'''import os
import ssl
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

# Fix for SSL Certificate Error when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context

def create_and_train_model():
    print("Loading MNIST dataset...")
    (train_images, train_labels), (test_images, test_labels) = mnist.load_data()

    # Normalize pixel values to be between 0 and 1
    train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
    test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

    print("Building CNN Model...")
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5), # Prevent overfitting
        layers.Dense(10, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    print("Training Model...")
    history = model.fit(train_images, train_labels, epochs=5, 
                        validation_data=(test_images, test_labels))

    # Save the model
    os.makedirs('model', exist_ok=True)
    model.save('model/digit_recognizer.keras')
    print("Model saved to model/digit_recognizer.keras")

    # Plot training accuracy and loss
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.savefig('model/training_history.png')
    print("Training history plot saved to model/training_history.png")
    plt.show()

if __name__ == "__main__":
    create_and_train_model()''',

        "app.py": r'''import os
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
    app.run(debug=True, port=5000)''',

        "templates/index.html": r'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NeuroDigit | Advanced AI Digit Recognizer</title>
    
    <!-- Tailwind CSS -->
    <script src="https://cdn.tailwindcss.com"></script>
    
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    
    <!-- FontAwesome -->
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    
    <!-- Custom CSS -->
    <link rel="stylesheet" href="{{ url_for('static', filename='css/style.css') }}">
    
    <script>
        tailwind.config = {
            darkMode: 'class',
            theme: {
                extend: {
                    colors: {
                        brand: {
                            light: '#4f46e5',
                            dark: '#818cf8',
                        }
                    }
                }
            }
        }
    </script>
</head>
<body class="bg-gradient-to-br from-indigo-100 via-purple-100 to-pink-100 dark:from-gray-900 dark:via-gray-800 dark:to-gray-900 min-h-screen transition-colors duration-500 text-gray-800 dark:text-gray-100 font-sans">

    <!-- Navbar -->
    <nav class="glass-nav sticky top-0 z-50 px-6 py-4 flex justify-between items-center">
        <div class="flex items-center gap-3">
            <div class="bg-indigo-600 text-white p-2 rounded-lg shadow-lg">
                <i class="fa-solid fa-brain text-xl"></i>
            </div>
            <h1 class="text-2xl font-bold tracking-tight">Neuro<span class="text-indigo-600 dark:text-indigo-400">Digit</span></h1>
        </div>
        <div class="flex gap-4 items-center">
            <button id="themeToggle" class="p-2 rounded-full hover:bg-gray-200 dark:hover:bg-gray-700 transition">
                <i class="fa-solid fa-moon text-xl" id="themeIcon"></i>
            </button>
            <a href="https://github.com" target="_blank" class="p-2 rounded-full hover:bg-gray-200 dark:hover:bg-gray-700 transition">
                <i class="fa-brands fa-github text-xl"></i>
            </a>
        </div>
    </nav>

    <main class="container mx-auto px-4 py-8 grid grid-cols-1 lg:grid-cols-12 gap-8">
        
        <!-- Left Column: Input Methods -->
        <div class="lg:col-span-7 space-y-6">
            <div class="glass-card rounded-2xl p-6 shadow-xl">
                <h2 class="text-xl font-semibold mb-4 flex items-center gap-2">
                    <i class="fa-solid fa-wand-magic-sparkles text-indigo-500"></i> Data Input
                </h2>
                
                <!-- Tabs -->
                <div class="flex space-x-2 border-b border-gray-200 dark:border-gray-700 mb-6">
                    <button class="tab-btn active px-4 py-2 font-medium text-indigo-600 dark:text-indigo-400 border-b-2 border-indigo-600" data-target="canvas-panel">
                        <i class="fa-solid fa-pen-nib"></i> Draw
                    </button>
                    <button class="tab-btn px-4 py-2 font-medium text-gray-500 hover:text-gray-700 dark:hover:text-gray-300" data-target="upload-panel">
                        <i class="fa-solid fa-cloud-arrow-up"></i> Upload
                    </button>
                    <button class="tab-btn px-4 py-2 font-medium text-gray-500 hover:text-gray-700 dark:hover:text-gray-300" data-target="camera-panel">
                        <i class="fa-solid fa-camera"></i> Camera
                    </button>
                </div>

                <!-- Panels -->
                <!-- 1. Canvas Panel -->
                <div id="canvas-panel" class="tab-content block">
                    <div class="flex flex-col items-center">
                        <div class="canvas-container bg-white dark:bg-gray-100 rounded-xl shadow-inner border-2 border-dashed border-gray-300 dark:border-gray-500 overflow-hidden relative">
                            <canvas id="drawingCanvas" width="280" height="280" class="cursor-crosshair touch-none"></canvas>
                        </div>
                        <div class="flex gap-4 mt-4 w-full justify-center">
                            <button id="clearCanvas" class="btn-secondary px-6 py-2 rounded-lg font-medium shadow-sm transition">
                                <i class="fa-solid fa-eraser"></i> Clear
                            </button>
                            <button id="predictCanvas" class="btn-primary px-6 py-2 rounded-lg font-medium shadow-md transition text-white">
                                <i class="fa-solid fa-microchip"></i> Predict
                            </button>
                        </div>
                    </div>
                </div>

                <!-- 2. Upload Panel -->
                <div id="upload-panel" class="tab-content hidden">
                    <div id="dropZone" class="border-2 border-dashed border-indigo-300 dark:border-indigo-700 rounded-xl p-10 flex flex-col items-center justify-center text-center bg-indigo-50 dark:bg-gray-800/50 hover:bg-indigo-100 dark:hover:bg-gray-800 transition cursor-pointer h-[320px]">
                        <i class="fa-solid fa-cloud-arrow-up text-5xl text-indigo-400 mb-4"></i>
                        <p class="text-lg font-medium">Drag & Drop Image Here</p>
                        <p class="text-sm text-gray-500 dark:text-gray-400 mt-1">or click to browse files</p>
                        <input type="file" id="fileInput" class="hidden" accept="image/png, image/jpeg, image/jpg">
                        <img id="imagePreview" class="hidden mt-4 max-h-[150px] rounded shadow-md" alt="Preview">
                    </div>
                </div>

                <!-- 3. Camera Panel -->
                <div id="camera-panel" class="tab-content hidden">
                    <div class="flex flex-col items-center">
                        <div class="relative bg-black rounded-xl overflow-hidden shadow-inner h-[280px] w-full max-w-[350px]">
                            <video id="webcam" class="w-full h-full object-cover" autoplay playsinline></video>
                            <div id="cameraOverlay" class="absolute inset-0 border-4 border-indigo-500 border-opacity-50 m-8 rounded-lg pointer-events-none"></div>
                        </div>
                        <div class="flex gap-4 mt-4">
                            <button id="startCamera" class="btn-secondary px-6 py-2 rounded-lg font-medium shadow-sm transition">
                                <i class="fa-solid fa-video"></i> Start
                            </button>
                            <button id="captureCamera" class="btn-primary px-6 py-2 rounded-lg font-medium shadow-md transition text-white hidden">
                                <i class="fa-solid fa-camera-retro"></i> Capture & Predict
                            </button>
                        </div>
                    </div>
                </div>

            </div>
        </div>

        <!-- Right Column: Results & Analytics -->
        <div class="lg:col-span-5 space-y-6">
            
            <!-- Result Card -->
            <div class="glass-card rounded-2xl p-6 shadow-xl relative overflow-hidden">
                <!-- Loading Overlay -->
                <div id="loadingOverlay" class="absolute inset-0 bg-white/80 dark:bg-gray-900/80 backdrop-blur-sm z-10 hidden flex-col items-center justify-center">
                    <div class="loader ease-linear rounded-full border-4 border-t-4 border-gray-200 h-12 w-12 mb-4"></div>
                    <p class="font-semibold animate-pulse">AI is thinking...</p>
                </div>

                <div class="flex justify-between items-start mb-4">
                    <h2 class="text-xl font-semibold flex items-center gap-2">
                        <i class="fa-solid fa-chart-pie text-pink-500"></i> AI Analysis
                    </h2>
                    <button id="downloadReport" class="text-sm text-indigo-600 dark:text-indigo-400 hover:underline hidden">
                        <i class="fa-solid fa-download"></i> Report
                    </button>
                </div>

                <div class="flex items-center gap-6 mb-6">
                    <div class="w-24 h-24 rounded-2xl bg-gradient-to-br from-indigo-500 to-purple-600 flex items-center justify-center shadow-lg transform transition hover:scale-105">
                        <span id="predictedDigit" class="text-5xl font-bold text-white">-</span>
                    </div>
                    <div>
                        <p class="text-sm text-gray-500 dark:text-gray-400 uppercase tracking-wide font-semibold">Predicted Digit</p>
                        <div class="mt-2">
                            <div class="flex justify-between text-sm mb-1">
                                <span class="font-medium">Confidence</span>
                                <span id="confidenceText" class="font-bold text-green-500">0%</span>
                            </div>
                            <div class="w-full bg-gray-200 dark:bg-gray-700 rounded-full h-2.5">
                                <div id="confidenceBar" class="bg-green-500 h-2.5 rounded-full transition-all duration-1000 ease-out" style="width: 0%"></div>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Error Message Container -->
                <div id="errorAlert" class="hidden bg-red-100 border border-red-400 text-red-700 px-4 py-3 rounded relative mb-4" role="alert">
                    <span class="block sm:inline" id="errorMessage">Error!</span>
                </div>

                <!-- Chart -->
                <div class="h-48 w-full relative">
                    <canvas id="probabilityChart"></canvas>
                </div>
            </div>

            <!-- History Card -->
            <div class="glass-card rounded-2xl p-6 shadow-xl">
                <h2 class="text-lg font-semibold mb-4 flex items-center gap-2">
                    <i class="fa-solid fa-clock-rotate-left text-purple-500"></i> Recent History
                </h2>
                <div id="historyList" class="space-y-3">
                    <p class="text-sm text-gray-500 italic text-center">No predictions yet.</p>
                </div>
            </div>

        </div>
    </main>

    <script src="{{ url_for('static', filename='js/app.js') }}"></script>
</body>
</html>''',

        "static/css/style.css": r'''/* Glassmorphism Classes */
.glass-nav {
    background: rgba(255, 255, 255, 0.4);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.3);
}

.glass-card {
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.4);
}

/* Dark mode glass variants */
.dark .glass-nav {
    background: rgba(17, 24, 39, 0.6);
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}

.dark .glass-card {
    background: rgba(31, 41, 55, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.1);
}

/* Buttons */
.btn-primary {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%);
}
.btn-primary:hover {
    background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%);
    transform: translateY(-1px);
}

.btn-secondary {
    background: #e5e7eb;
    color: #374151;
}
.btn-secondary:hover {
    background: #d1d5db;
}

.dark .btn-secondary {
    background: #374151;
    color: #f3f4f6;
}
.dark .btn-secondary:hover {
    background: #4b5563;
}

/* Loader Animation */
.loader {
    border-top-color: #6366f1;
    -webkit-animation: spinner 1.5s linear infinite;
    animation: spinner 1.5s linear infinite;
}

@keyframes spinner {
    0% { transform: rotate(0deg); }
    100% { transform: rotate(360deg); }
}

/* Canvas Container */
.canvas-container {
    width: 280px;
    height: 280px;
    /* Force touch action for mobile drawing */
    touch-action: none; 
}''',

        "static/js/app.js": r'''document.addEventListener("DOMContentLoaded", () => {
    // === State & DOM Elements ===
    let currentTab = 'canvas-panel';
    let predictionHistory = [];
    let probabilityChart = null;

    // Canvas Elements
    const canvas = document.getElementById('drawingCanvas');
    const ctx = canvas.getContext('2d');
    const clearBtn = document.getElementById('clearCanvas');
    const predictBtn = document.getElementById('predictCanvas');

    // Upload Elements
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const imagePreview = document.getElementById('imagePreview');

    // Camera Elements
    const video = document.getElementById('webcam');
    const startCameraBtn = document.getElementById('startCamera');
    const captureCameraBtn = document.getElementById('captureCamera');
    let stream = null;

    // UI Elements
    const loadingOverlay = document.getElementById('loadingOverlay');
    const predictedDigitEl = document.getElementById('predictedDigit');
    const confidenceTextEl = document.getElementById('confidenceText');
    const confidenceBarEl = document.getElementById('confidenceBar');
    const historyListEl = document.getElementById('historyList');
    const errorAlert = document.getElementById('errorAlert');
    const errorMessage = document.getElementById('errorMessage');
    const downloadBtn = document.getElementById('downloadReport');

    // === Initialization ===
    initCanvas();
    initChart();
    initThemeToggle();

    // === Tab Switching Logic ===
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active states
            tabBtns.forEach(b => {
                b.classList.remove('active', 'text-indigo-600', 'dark:text-indigo-400', 'border-b-2', 'border-indigo-600');
                b.classList.add('text-gray-500');
            });
            tabContents.forEach(c => c.classList.add('hidden'));

            // Set active state
            btn.classList.add('active', 'text-indigo-600', 'dark:text-indigo-400', 'border-b-2', 'border-indigo-600');
            btn.classList.remove('text-gray-500');
            
            currentTab = btn.getAttribute('data-target');
            document.getElementById(currentTab).classList.remove('hidden');

            // Handle Camera cleanup
            if (currentTab !== 'camera-panel' && stream) {
                stopCamera();
            }
        });
    });

    // === 1. Canvas Logic ===
    let isDrawing = false;

    function initCanvas() {
        ctx.fillStyle = "white"; // White background
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.lineWidth = 18;
        ctx.lineCap = "round";
        ctx.strokeStyle = "black"; // Draw with black ink
    }

    function startPosition(e) {
        isDrawing = true;
        draw(e);
    }

    function endPosition() {
        isDrawing = false;
        ctx.beginPath();
    }

    function draw(e) {
        if (!isDrawing) return;
        
        e.preventDefault(); // Prevent scrolling on touch
        
        let x, y;
        if (e.type.includes('touch')) {
            const rect = canvas.getBoundingClientRect();
            x = e.touches[0].clientX - rect.left;
            y = e.touches[0].clientY - rect.top;
        } else {
            x = e.offsetX;
            y = e.offsetY;
        }

        ctx.lineTo(x, y);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x, y);
    }

    // Mouse events
    canvas.addEventListener('mousedown', startPosition);
    canvas.addEventListener('mouseup', endPosition);
    canvas.addEventListener('mousemove', draw);
    canvas.addEventListener('mouseleave', endPosition);

    // Touch events
    canvas.addEventListener('touchstart', startPosition, {passive: false});
    canvas.addEventListener('touchend', endPosition);
    canvas.addEventListener('touchmove', draw, {passive: false});

    clearBtn.addEventListener('click', initCanvas);
    
    predictBtn.addEventListener('click', () => {
        const dataURL = canvas.toDataURL('image/png');
        sendPredictionRequest(dataURL);
    });

    // === 2. Upload Logic ===
    dropZone.addEventListener('click', () => fileInput.click());

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('bg-indigo-100', 'dark:bg-gray-700');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('bg-indigo-100', 'dark:bg-gray-700');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('bg-indigo-100', 'dark:bg-gray-700');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', function() {
        if (this.files.length) handleFile(this.files[0]);
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            showError("Please upload a valid image file.");
            return;
        }
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            imagePreview.classList.remove('hidden');
            // Auto predict on upload
            sendPredictionRequest(e.target.result);
        };
        reader.readAsDataURL(file);
    }

    // === 3. Camera Logic ===
    startCameraBtn.addEventListener('click', async () => {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } });
            video.srcObject = stream;
            startCameraBtn.classList.add('hidden');
            captureCameraBtn.classList.remove('hidden');
        } catch (err) {
            showError("Camera access denied or unavailable.");
        }
    });

    captureCameraBtn.addEventListener('click', () => {
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = video.videoWidth;
        tempCanvas.height = video.videoHeight;
        tempCanvas.getContext('2d').drawImage(video, 0, 0);
        
        // Flash effect
        video.classList.add('opacity-50');
        setTimeout(() => video.classList.remove('opacity-50'), 150);

        const dataURL = tempCanvas.toDataURL('image/png');
        sendPredictionRequest(dataURL);
    });

    function stopCamera() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            video.srcObject = null;
            startCameraBtn.classList.remove('hidden');
            captureCameraBtn.classList.add('hidden');
        }
    }

    // === API Communication ===
    async function sendPredictionRequest(base64Image) {
        hideError();
        loadingOverlay.classList.remove('hidden');
        loadingOverlay.classList.add('flex');

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Image })
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || "Server Error");
            }

            updateDashboard(result);
            downloadBtn.classList.remove('hidden');

        } catch (error) {
            showError(error.message);
        } finally {
            loadingOverlay.classList.add('hidden');
            loadingOverlay.classList.remove('flex');
        }
    }

    // === Dashboard UI Updates ===
    function updateDashboard(data) {
        const { prediction, confidence, probabilities } = data;

        // Animate Result Card
        predictedDigitEl.innerText = prediction;
        predictedDigitEl.parentElement.classList.add('scale-110');
        setTimeout(() => predictedDigitEl.parentElement.classList.remove('scale-110'), 300);

        // Progress Bar
        const confPercent = (confidence * 100).toFixed(2);
        confidenceTextEl.innerText = `${confPercent}%`;
        confidenceBarEl.style.width = `${confPercent}%`;
        
        // Color coding based on confidence
        if (confidence > 0.8) {
            confidenceBarEl.className = "h-2.5 rounded-full transition-all duration-1000 ease-out bg-green-500";
            confidenceTextEl.className = "font-bold text-green-500";
        } else if (confidence > 0.5) {
            confidenceBarEl.className = "h-2.5 rounded-full transition-all duration-1000 ease-out bg-yellow-500";
            confidenceTextEl.className = "font-bold text-yellow-500";
        } else {
            confidenceBarEl.className = "h-2.5 rounded-full transition-all duration-1000 ease-out bg-red-500";
            confidenceTextEl.className = "font-bold text-red-500";
        }

        // Update Chart
        probabilityChart.data.datasets[0].data = probabilities;
        probabilityChart.update();

        // Update History
        addToHistory(prediction, confPercent);
    }

    function addToHistory(pred, conf) {
        const time = new Date().toLocaleTimeString();
        predictionHistory.unshift({ pred, conf, time });
        if (predictionHistory.length > 5) predictionHistory.pop();

        historyListEl.innerHTML = '';
        predictionHistory.forEach(item => {
            const html = `
                <div class="flex justify-between items-center bg-white/50 dark:bg-gray-800/50 p-3 rounded-lg border border-gray-100 dark:border-gray-700">
                    <div class="flex items-center gap-3">
                        <div class="bg-indigo-100 dark:bg-indigo-900 text-indigo-700 dark:text-indigo-300 w-8 h-8 rounded-full flex items-center justify-center font-bold">
                            ${item.pred}
                        </div>
                        <span class="text-sm text-gray-500 dark:text-gray-400">${item.time}</span>
                    </div>
                    <span class="text-sm font-medium ${item.conf > 80 ? 'text-green-500' : 'text-yellow-500'}">${item.conf}%</span>
                </div>
            `;
            historyListEl.insertAdjacentHTML('beforeend', html);
        });
    }

    function initChart() {
        const ctxChart = document.getElementById('probabilityChart').getContext('2d');
        
        Chart.defaults.color = document.body.classList.contains('dark') ? '#9ca3af' : '#4b5563';

        probabilityChart = new Chart(ctxChart, {
            type: 'bar',
            data: {
                labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
                datasets: [{
                    label: 'Probability',
                    data: [0,0,0,0,0,0,0,0,0,0],
                    backgroundColor: 'rgba(99, 102, 241, 0.6)',
                    borderColor: 'rgba(99, 102, 241, 1)',
                    borderWidth: 1,
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: { beginAtZero: true, max: 1, display: false },
                    x: { grid: { display: false } }
                },
                plugins: { legend: { display: false } },
                animation: { duration: 800, easing: 'easeOutQuart' }
            }
        });
    }

    // === Utilities & Extra Features ===
    function showError(msg) {
        errorMessage.innerText = msg;
        errorAlert.classList.remove('hidden');
    }

    function hideError() {
        errorAlert.classList.add('hidden');
    }

    function initThemeToggle() {
        const btn = document.getElementById('themeToggle');
        const icon = document.getElementById('themeIcon');
        
        // Check local storage or system pref
        if (localStorage.theme === 'dark' || (!('theme' in localStorage) && window.matchMedia('(prefers-color-scheme: dark)').matches)) {
            document.documentElement.classList.add('dark');
            icon.classList.replace('fa-moon', 'fa-sun');
        } else {
            document.documentElement.classList.remove('dark');
        }

        btn.addEventListener('click', () => {
            document.documentElement.classList.toggle('dark');
            if (document.documentElement.classList.contains('dark')) {
                localStorage.theme = 'dark';
                icon.classList.replace('fa-moon', 'fa-sun');
                Chart.defaults.color = '#9ca3af';
            } else {
                localStorage.theme = 'light';
                icon.classList.replace('fa-sun', 'fa-moon');
                Chart.defaults.color = '#4b5563';
            }
            if(probabilityChart) probabilityChart.update();
        });
    }

    downloadBtn.addEventListener('click', () => {
        if(predictionHistory.length === 0) return;
        const last = predictionHistory[0];
        const content = `NeuroDigit AI Report\n==================\nTime: ${last.time}\nPredicted Digit: ${last.pred}\nConfidence: ${last.conf}%\n\nGenerated by NeuroDigit Dashboard.`;
        const blob = new Blob([content], { type: 'text/plain' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `Prediction_Report_${last.pred}.txt`;
        a.click();
        URL.revokeObjectURL(url);
    });
});''',

        "README.md": r'''# NeuroDigit: Advanced AI Digit Recognizer & Interactive Dashboard

NeuroDigit is a production-level, full-stack Artificial Intelligence web application that utilizes a deep Convolutional Neural Network (CNN) to predict handwritten digits in real-time. It features a modern, responsive Glassmorphism UI/UX and comprehensive interactive methods for data input.

## 🚀 Features

*   **Deep Learning Model:** Custom-built CNN using TensorFlow/Keras trained on the MNIST dataset.
*   **Multi-Modal Input:**
    *   Interactive Drawing Canvas (supports touch devices).
    *   Drag & Drop Image Uploading.
    *   Live Webcam Capture.
*   **Real-time Predictions:** AJAX/Fetch API ensures predictions are rendered instantly without page reloads.
*   **Premium UI/UX:** Built with Tailwind CSS, utilizing Glassmorphism (translucency + blurring), fluid animations, and Dark/Light mode toggling.
*   **Data Visualization:** Real-time probability distributions plotted beautifully using Chart.js.
*   **Robust Preprocessing:** Uses OpenCV in the Python backend to center, scale, and clean images (handling transparency, colors, and bounding boxes) to perfectly mimic MNIST training data formats.

## 🛠 Tech Stack

*   **Backend:** Python 3, Flask, Werkzeug
*   **AI / Machine Learning:** TensorFlow, Keras, NumPy
*   **Computer Vision:** OpenCV (`opencv-python-headless`), Pillow
*   **Frontend:** HTML5, Tailwind CSS, Vanilla JavaScript (ES6+), Chart.js, FontAwesome

## ⚙️ Step-by-Step Run Instructions

### 1. Clone & Setup Environment
```bash
# Clone the repo (or navigate to folder)
cd digit-recognizer-dashboard

# Create a virtual environment (Recommended)
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the AI Model
Before starting the web server, you need to train the CNN model and generate the `.h5` file.
```bash
python train_model.py
```
*Wait for the 5 epochs to finish. It will plot the accuracy graphs and save `digit_recognizer.h5` inside the `/model` directory.*

### 3. Run the Web Application
Start the Flask server:
```bash
python app.py
```
*The server will start on port 5000.*

### 4. Open Dashboard
Open your web browser and navigate to:
**http://localhost:5000**

## 📜 License
MIT License'''
    }

    # 3. Write Files
    for filepath, content in files.items():
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")
        print(f"📄 Created file: {filepath}")

    print("\n✅ Project setup complete! Follow these steps next:")
    print("   1. python -m venv venv")
    print("   2. source venv/bin/activate (or venv\\Scripts\\activate on Windows)")
    print("   3. pip install -r requirements.txt")
    print("   4. python train_model.py")
    print("   5. python app.py")

if __name__ == "__main__":
    bootstrap_project()
