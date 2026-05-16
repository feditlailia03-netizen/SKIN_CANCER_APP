"""
Skin Cancer Prediction Web Application
========================================
Flask app that uses a pre-trained VGG16 Keras model to classify
skin lesion images as Benign or Malignant.
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import numpy as np

# ── TensorFlow / Keras imports ──────────────────────────────────────────────
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image

# ── App configuration ───────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "super_secret_key_skin_cancer_app"

UPLOAD_FOLDER = os.path.join("static", "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Create uploads directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Hardcoded credentials (simple session-based auth) ───────────────────────
VALID_USERNAME = "admin"
VALID_PASSWORD = "admin123"

# ── In-memory patient records (replaces MySQL) ──────────────────────────────
patients_list = []

# ── Load AI Model ───────────────────────────────────────────────────────────
MODEL_PATH = os.path.join("model", "vgg16_malignant_benign.h5")

try:
    model = load_model(MODEL_PATH)
    print(f"[OK] Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    model = None
    print(f"[ERROR] Error loading model: {e}")


# ── Prediction Helper ──────────────────────────────────────────────────────
def predict_image(image_path):
    """
    Preprocess an image and run it through the model.

    Steps:
        1. Load and resize image to 224×224
        2. Convert to numpy array
        3. Normalize pixel values to [0, 1]
        4. Expand dimensions for batch input
        5. Predict using the loaded model

    Returns:
        dict with keys: label (str), confidence (float 0-100)
    """
    if model is None:
        raise RuntimeError("Model is not loaded. Check model file path.")

    # Load image and resize to VGG16 expected input
    img = keras_image.load_img(image_path, target_size=(224, 224))

    # Convert to array and normalize
    img_array = keras_image.img_to_array(img) / 255.0

    # Add batch dimension → (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # Run prediction
    prediction = model.predict(img_array)[0][0]

    # Interpret binary output
    if prediction > 0.5:
        label = "Malignant"
        confidence = round(float(prediction) * 100, 2)
    else:
        label = "Benign"
        confidence = round((1 - float(prediction)) * 100, 2)

    return {"label": label, "confidence": confidence}


# ── Auth guard helper ───────────────────────────────────────────────────────
def login_required(f):
    """Simple decorator — redirects to /login if not authenticated."""
    from functools import wraps

    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            flash("Please log in first.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)

    return decorated


# ═══════════════════════════════════════════════════════════════════════════
#  ROUTES
# ═══════════════════════════════════════════════════════════════════════════

# ── Root → redirect to login ────────────────────────────────────────────────
@app.route("/")
def index():
    return redirect(url_for("login"))


# ── Login ────────────────────────────────────────────────────────────────────
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if username == VALID_USERNAME and password == VALID_PASSWORD:
            session["user"] = username
            flash("Login successful ✔", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password ❌", "danger")

    return render_template("login.html")


# ── Dashboard ────────────────────────────────────────────────────────────────
@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html", user=session.get("user"))


# ── Patients (static page, in-memory data) ──────────────────────────────────
@app.route("/patients")
@login_required
def patients():
    return render_template("patients.html", patients=patients_list)


# ── Predict ──────────────────────────────────────────────────────────────────
@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    if request.method == "POST":
        # ── Validate file upload ────────────────────────────────────────
        if "image" not in request.files:
            flash("No file part in the request.", "warning")
            return redirect(url_for("predict"))

        file = request.files["image"]

        if file.filename == "":
            flash("Please select an image to upload.", "warning")
            return redirect(url_for("predict"))

        # ── Optional patient info ───────────────────────────────────────
        patient_name = request.form.get("name", "Unknown")
        patient_age = request.form.get("age", "N/A")

        try:
            # Save uploaded file
            filename = file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            # Run prediction
            result = predict_image(filepath)

            # Store patient record in-memory
            patients_list.append({
                "name": patient_name,
                "age": patient_age,
                "result": result["label"],
                "confidence": result["confidence"],
                "image_path": filepath.replace("\\", "/"),
            })

            flash("Analysis completed successfully.", "success")

            return redirect(url_for(
                "result",
                label=result["label"],
                confidence=result["confidence"],
                img=filepath.replace("\\", "/"),
            ))

        except Exception as e:
            print(f"[ERROR] Prediction error: {e}")
            flash(f"An error occurred during analysis: {e}", "danger")
            return redirect(url_for("predict"))

    return render_template("predict.html")


# ── Result ───────────────────────────────────────────────────────────────────
@app.route("/result")
@login_required
def result():
    label = request.args.get("label", "N/A")
    confidence = request.args.get("confidence", "N/A")
    img = request.args.get("img", "")

    return render_template(
        "result.html",
        result=label,
        confidence=confidence,
        image_path=img,
    )


# ── Logout ───────────────────────────────────────────────────────────────────
@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ═══════════════════════════════════════════════════════════════════════════
#  RUN
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app.run(debug=True)