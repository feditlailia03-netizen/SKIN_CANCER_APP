# 🩺 SkinAI — AI-Powered Skin Cancer Detection

A Flask-based web application that uses a pre-trained **VGG16 deep learning model** to classify skin lesion images as **Benign** or **Malignant** with a confidence score.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey?logo=flask)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- **AI Prediction** — Upload a dermoscopy image and get an instant Benign/Malignant classification with confidence percentage
- **Session-based Authentication** — Simple login system to protect all routes
- **Patient Records** — In-memory patient history tracking with diagnosis results
- **Drag & Drop Upload** — Modern file upload with image preview
- **Responsive Dark UI** — Premium glassmorphism design with animations
- **Confidence Visualization** — Animated progress bar showing model certainty

---

## 📁 Project Structure

```
SKIN_CANCER_APP/
│
├── model/
│   └── vgg16_malignant_benign.h5   # Pre-trained Keras model (~130MB)
│
├── static/
│   ├── style.css                    # Premium dark-mode stylesheet
│   └── uploads/                     # Uploaded images (auto-created)
│
├── templates/
│   ├── login.html                   # Login page
│   ├── dashboard.html               # Main dashboard
│   ├── predict.html                 # Image upload & analysis
│   ├── result.html                  # Prediction results
│   └── patients.html                # Patient records table
│
├── app.py                           # Flask application
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/feditlailia03-netizen/SKIN_CANCER_APP.git
   cd SKIN_CANCER_APP
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add the model file**

   Place your pre-trained VGG16 model (`vgg16_malignant_benign.h5`) in the `model/` directory.

   > **Note:** The `.h5` model file is ~130MB and is excluded from the repository via `.gitignore`. You need to obtain it separately.

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open in browser**
   ```
   http://127.0.0.1:5000
   ```

### Login Credentials

| Username | Password   |
|----------|------------|
| `admin`  | `admin123` |

---

## 🧠 AI Model Details

| Property       | Value                          |
|----------------|--------------------------------|
| Architecture   | VGG16 (Transfer Learning)      |
| Input Size     | 224 × 224 × 3                  |
| Output         | Binary (Sigmoid)               |
| Classes        | 0 → Benign, 1 → Malignant     |
| Format         | Keras `.h5`                    |

### Preprocessing Pipeline

1. Resize image to **224×224** pixels
2. Convert to NumPy array
3. Normalize pixel values to **[0, 1]** (divide by 255)
4. Expand dimensions to `(1, 224, 224, 3)` for batch input

---

## 🛣️ Routes

| Route        | Method     | Description                        | Auth Required |
|--------------|------------|------------------------------------|---------------|
| `/`          | GET        | Redirect to login                  | No            |
| `/login`     | GET, POST  | User authentication                | No            |
| `/dashboard` | GET        | Main dashboard with action cards   | Yes           |
| `/predict`   | GET, POST  | Upload image & run AI prediction   | Yes           |
| `/result`    | GET        | Display prediction results         | Yes           |
| `/patients`  | GET        | View patient analysis history      | Yes           |
| `/logout`    | GET        | Clear session and redirect         | No            |

---

## 🖼️ Screenshots

### Login Page
Glassmorphism card with animated background blobs.

### Dashboard
Action cards for quick navigation, model info stats bar.

### Analysis Page
Drag-and-drop image upload with live preview and loading spinner.

### Result Page
Color-coded diagnosis badge, animated confidence bar, and clinical advisory note.

---

## 📦 Dependencies

```
flask
tensorflow
numpy
pillow
```

---

## ⚠️ Disclaimer

This application is for **educational and demonstration purposes only**. It is **not** a medical device and should **not** be used for clinical diagnosis. Always consult a qualified dermatologist for skin cancer screening.

---

## 👨‍💻 Author

**Fedi Tlailia**
- GitHub: [@feditlailia03-netizen](https://github.com/feditlailia03-netizen)

---

## 📄 License

This project is licensed under the MIT License.
