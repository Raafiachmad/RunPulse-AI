
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "Data" / "Processed"
RESULT_DIR = ROOT_DIR / "notebooks" / "results"


@st.cache_data
def load_workout_data():
    """Memuat seluruh workout dari train, validation, dan test."""

    files = {
        "train": DATA_DIR / "train.parquet",
        "validation": DATA_DIR / "validation.parquet",
        "test": DATA_DIR / "test.parquet",
    }

    frames = []

    for split, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Dataset tidak ditemukan: {path}")

        frame = pd.read_parquet(path).copy()
        frame["split"] = split
        frames.append(frame)

    data = pd.concat(frames, ignore_index=True)

    required = [
        "workout_id",
        "user_id",
        "workout_type",
        "duration_min",
        "hr_mean",
        "speed_mean",
        "split",
    ]

    missing = [column for column in required if column not in data.columns]

    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    numeric_columns = [
        "duration_min",
        "hr_mean",
        "hr_std",
        "hr_min",
        "hr_max",
        "speed_mean",
        "speed_max",
        "altitude_gain",
        "data_points",
    ]

    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["workout_type"] = (
        data["workout_type"].fillna("UNKNOWN").astype(str)
    )

    return data


@st.cache_data
def load_model_results():
    path = RESULT_DIR / "evaluation_original_scale.csv"

    if not path.exists():
        raise FileNotFoundError(f"Hasil evaluasi tidak ditemukan: {path}")

    results = pd.read_csv(path)

    required = ["Model", "MAE", "RMSE", "R2"]
    missing = [column for column in required if column not in results.columns]

    if missing:
        raise ValueError(f"Kolom evaluasi tidak ditemukan: {missing}")

    return results
