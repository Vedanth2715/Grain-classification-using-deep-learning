"""Flask web application for grain classification."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request, session
from werkzeug.utils import secure_filename

from src.utils.config import (
    BEST_MODEL_PATH,
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    PROJECT_ROOT,
)
from src.utils.logging_setup import setup_logging

logger = setup_logging("app")

app = Flask(__name__)
app.secret_key = "grain-classification-secret-key-change-in-production"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

UPLOAD_FOLDER = PROJECT_ROOT / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

# Global model cache
_model: tf.keras.Model | None = None
_class_names: list[str] = []


def allowed_file(filename: str) -> bool:
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model() -> tuple[tf.keras.Model, list[str]]:
    """Load model and class names (cached after first load)."""
    global _model, _class_names

    if _model is not None:
        return _model, _class_names

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {BEST_MODEL_PATH}. Run 'python train.py' first."
        )

    _model = tf.keras.models.load_model(str(BEST_MODEL_PATH))

    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
            _class_names = json.load(f)
    else:
        _class_names = ["Barley", "Maize", "Oats", "Rice", "Wheat"]

    logger.info("Model loaded successfully. Classes: %s", _class_names)
    return _model, _class_names


def preprocess_image(image_path: Path) -> np.ndarray:
    """Preprocess an image for prediction."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Could not read the uploaded image.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return np.expand_dims(image, axis=0)


def predict_grain(image_path: Path) -> dict:
    """Run prediction on a single image and return results."""
    model, class_names = load_model()
    batch = preprocess_image(image_path)
    probabilities = model.predict(batch, verbose=0)[0]

    predicted_idx = int(np.argmax(probabilities))
    predicted_class = class_names[predicted_idx]
    confidence = float(probabilities[predicted_idx])

    class_probabilities = {
        class_names[i]: round(float(probabilities[i]), 4)
        for i in range(len(class_names))
    }

    return {
        "predicted_grain": predicted_class,
        "confidence": round(confidence, 4),
        "probabilities": class_probabilities,
    }


@app.route("/")
def index():
    """Render the main page."""
    history = session.get("prediction_history", [])
    return render_template("index.html", history=history)


@app.route("/predict", methods=["POST"])
def predict():
    """Handle image upload and return prediction."""
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image file provided."}), 400

        file = request.files["image"]
        if file.filename == "" or file.filename is None:
            return jsonify({"error": "No file selected."}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type. Use JPG, PNG, or BMP."}), 400

        # Save uploaded file
        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        save_path = UPLOAD_FOLDER / unique_name
        file.save(str(save_path))

        # Predict
        result = predict_grain(save_path)

        # Update session history
        history_entry = {
            "filename": filename,
            "image_url": f"/static/uploads/{unique_name}",
            "predicted_grain": result["predicted_grain"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

        history = session.get("prediction_history", [])
        history.insert(0, history_entry)
        session["prediction_history"] = history[:10]  # Keep last 10

        return jsonify({
            "success": True,
            "message": "Prediction completed successfully!",
            **result,
            "image_url": history_entry["image_url"],
        })

    except FileNotFoundError as exc:
        logger.error("Model not loaded: %s", exc)
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.error("Prediction error: %s", exc, exc_info=True)
        return jsonify({"error": "An unexpected error occurred during prediction."}), 500


@app.route("/history")
def history():
    """Return prediction history for the current session."""
    return jsonify(session.get("prediction_history", []))


@app.route("/clear-history", methods=["POST"])
def clear_history():
    """Clear prediction history for the current session."""
    session["prediction_history"] = []
    return jsonify({"success": True})


if __name__ == "__main__":
    logger.info("Starting Grain Classification Flask App...")
    logger.info("Open http://127.0.0.1:5002 in your browser")
    app.run(debug=True, host="0.0.0.0", port=5002)
