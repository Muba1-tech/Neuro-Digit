# NeuroDigit: Advanced AI Digit Recognizer & Interactive Dashboard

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
MIT License
