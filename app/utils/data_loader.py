
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[2]

RESULT_DIR = ROOT_DIR / "notebooks" / "results"

DATA_PATH = RESULT_DIR / "workout_performance_features.csv"


@st.cache_data
def load_workout_data():
    """Memuat data fitur workout untuk dashboard."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset dashboard tidak ditemukan: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    required = [
        "workout_id",
        "user_id",
        "workout_type",
        "duration_min",
        "hr_mean",
        "speed_mean",
    ]

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom wajib tidak ditemukan: {missing}"
        )

    numeric_columns = [
        "duration_min",
        "data_points",
        "hr_mean",
        "hr_std",
        "hr_max",
        "speed_mean",
        "speed_median",
        "speed_std",
        "speed_p95",
        "altitude_mean",
        "altitude_gain",
    ]

    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

    data["workout_type"] = (
        data["workout_type"]
        .fillna("UNKNOWN")
        .astype(str)
    )

    # Dataset fitur ini berasal dari split training.
    data["split"] = "train"

    return data


@st.cache_data
def load_model_results():
    """Memuat hasil evaluasi model."""

    path = RESULT_DIR / "evaluation_original_scale.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Hasil evaluasi tidak ditemukan: {path}"
        )

    results = pd.read_csv(path)

    required = ["Model", "MAE", "RMSE", "R2"]

    missing = [
        column for column in required
        if column not in results.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom evaluasi tidak ditemukan: {missing}"
        )

    return results
