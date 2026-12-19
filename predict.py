"""
Inference CLI helper used by the Node/Express bridge or standalone checks
to run real predictions against trained_model.keras.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from preprocessing import BASE_DIR, preprocess_uploaded_image

MODEL_PATH = BASE_DIR / "trained_model.keras"


def predict_image(image_path: Path) -> dict:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")

    import tensorflow as tf

    model = tf.keras.models.load_model(MODEL_PATH)
    batch, _ = preprocess_uploaded_image(image_path)
    prob_not_fractured = float(model.predict(batch, verbose=0).ravel()[0])
    prob_fractured = 1.0 - prob_not_fractured

    fracture_detected = prob_fractured >= 0.5
    confidence = (prob_fractured if fracture_detected else prob_not_fractured) * 100.0

    return {
        "prediction": "FRACTURE DETECTED" if fracture_detected else "NO FRACTURE DETECTED",
        "fracture_detected": fracture_detected,
        "confidence": round(confidence, 2),
        "prob_fractured": round(prob_fractured * 100.0, 2),
        "prob_not_fractured": round(prob_not_fractured * 100.0, 2),
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Image path argument required"}))
        sys.exit(1)
    try:
        result = predict_image(Path(sys.argv[1]))
        print(json.dumps(result))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(2)
