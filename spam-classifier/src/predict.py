"""Inference helpers for loading saved joblib pipelines and predicting SMS spam."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import PROJECT_ROOT, clean_text

MODELS_DIR = PROJECT_ROOT / "models"
METADATA_PATH = MODELS_DIR / "training_metadata.json"

MODEL_FILE_MAP = {
    "Multinomial Naive Bayes": "multinomial_naive_bayes.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Linear Support Vector Machine (LinearSVC)": "linear_svc.joblib",
}


def load_training_metadata(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load saved training and evaluation metadata from disk."""
    meta_path = Path(models_dir) / "training_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Training metadata not found at '{meta_path}'. Run the training pipeline first."
        )
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_saved_model(
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
) -> tuple[str, Any]:
    """Load a specific saved joblib pipeline, or the best model if model_name is None."""
    models_dir = Path(models_dir)

    if model_name is None:
        meta = load_training_metadata(models_dir)
        model_name = meta["best_model_summary"]["best_model_name"]

    filename = MODEL_FILE_MAP.get(model_name)
    if filename is None:
        available = ", ".join(MODEL_FILE_MAP.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")

    model_path = models_dir / filename
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model '{model_path}' not found. Train the models first."
        )

    pipeline = joblib.load(model_path)
    return model_name, pipeline


def predict_message(
    message: str,
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
    pipeline: Any = None,
) -> dict[str, Any]:
    """Classify an SMS message as SPAM or NOT SPAM using a trained pipeline."""
    if message is None or not str(message).strip():
        raise ValueError("Please enter a non-empty SMS message to classify.")

    if pipeline is None:
        resolved_name, pipeline = load_saved_model(model_name=model_name, models_dir=models_dir)
    else:
        resolved_name = model_name or "Selected Model"

    cleaned = clean_text(message)
    model_input = cleaned if cleaned else str(message).strip().lower()

    pred_label_num = int(pipeline.predict([model_input])[0])
    is_spam = pred_label_num == 1
    prediction_label = "SPAM" if is_spam else "NOT SPAM"
    display_label = "Spam" if is_spam else "Not Spam (Ham)"

    supports_proba = bool(hasattr(pipeline, "predict_proba"))
    confidence: float | None = None
    spam_prob: float | None = None
    ham_prob: float | None = None
    probability_note: str | None = None

    if supports_proba:
        probs = pipeline.predict_proba([model_input])[0]
        ham_prob = float(probs[0])
        spam_prob = float(probs[1])
        confidence = float(probs[pred_label_num])
    else:
        probability_note = (
            f"{resolved_name} uses a linear decision margin rather than calibrated "
            "probability estimates, so confidence percentage is intentionally omitted."
        )

    return {
        "model_name": resolved_name,
        "raw_message": str(message),
        "cleaned_message": cleaned,
        "is_spam": is_spam,
        "prediction": prediction_label,
        "display_label": display_label,
        "supports_probability": supports_proba,
        "confidence": confidence,
        "spam_probability": spam_prob,
        "ham_probability": ham_prob,
        "probability_note": probability_note,
    }


if __name__ == "__main__":
    samples = [
        "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! Claim now call 09061701461.",
        "Hey, are we still meeting for lunch at 1pm near the library?",
    ]
    for sample in samples:
        res = predict_message(sample)
        conf_str = (
            f"{res['confidence'] * 100:.2f}%"
            if res["supports_probability"] and res["confidence"] is not None
            else "N/A (non-probabilistic)"
        )
        print(f"[{res['prediction']}] ({res['model_name']}, confidence={conf_str}) -> {sample}")
