
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
import tensorflow as tf


# =========================================================
# PATH PROJECT
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT_DIR / "notebooks" / "models"

SCALER_PATH = (
    ROOT_DIR
    / "notebooks"
    / "Data"
    / "normalized_sequences"
    / "scaler.json"
)


# =========================================================
# LOAD MODEL DAN SCALER
# =========================================================

@lru_cache(maxsize=1)
def load_runpulse_models():

    lstm_path = MODEL_DIR / "lstm_best.keras"
    cnn_path = MODEL_DIR / "cnn_best.keras"

    required_files = [
        lstm_path,
        cnn_path,
        SCALER_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {file_path}"
            )

    # Load model tanpa optimizer/training state
    lstm_model = tf.keras.models.load_model(
        lstm_path,
        compile=False
    )

    cnn_model = tf.keras.models.load_model(
        cnn_path,
        compile=False
    )

    # Load parameter normalisasi
    with open(SCALER_PATH, "r", encoding="utf-8") as file:
        scaler = json.load(file)

    # Validasi konfigurasi scaler
    expected_features = [
        "heart_rate",
        "speed",
        "altitude",
        "delta_seconds"
    ]

    if scaler["features"] != expected_features:
        raise ValueError(
            "Urutan fitur scaler tidak sesuai dengan model."
        )

    if scaler["target"] != "speed":
        raise ValueError(
            "Target scaler bukan speed."
        )

    if scaler["fitted_on"] != "train_only":
        raise ValueError(
            "Scaler harus dihitung dari data training saja."
        )

    # Validasi bentuk input model
    expected_shape = (None, 30, 4)

    if lstm_model.input_shape != expected_shape:
        raise ValueError("Bentuk input LSTM tidak sesuai.")

    if cnn_model.input_shape != expected_shape:
        raise ValueError("Bentuk input CNN tidak sesuai.")

    return {
        "lstm": lstm_model,
        "cnn": cnn_model,
        "scaler": scaler
    }


# =========================================================
# PREDIKSI KECEPATAN
# =========================================================

def predict_speed(X_normalized):

    models = load_runpulse_models()

    X = np.asarray(
        X_normalized,
        dtype=np.float32
    )

    if X.ndim == 2:
        X = X[np.newaxis, :, :]

    if X.ndim != 3 or X.shape[1:] != (30, 4):
        raise ValueError(
            "Input harus memiliki bentuk (jumlah_sampel, 30, 4)."
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Input mengandung NaN atau infinity."
        )

    # Prediksi dalam skala normalisasi
    lstm_normalized = models["lstm"].predict(
        X,
        verbose=0
    ).reshape(-1)

    cnn_normalized = models["cnn"].predict(
        X,
        verbose=0
    ).reshape(-1)

    scaler = models["scaler"]

    mean = float(scaler["target_mean"])
    std = float(scaler["target_std"])

    # Kembalikan ke skala kecepatan dataset
    lstm_raw = lstm_normalized * std + mean
    cnn_raw = cnn_normalized * std + mean

    # Nilai untuk tampilan aplikasi
    lstm_display = np.maximum(lstm_raw, 0)
    cnn_display = np.maximum(cnn_raw, 0)

    return {
        "lstm_raw": lstm_raw,
        "cnn_raw": cnn_raw,
        "lstm_display": lstm_display,
        "cnn_display": cnn_display
    }
