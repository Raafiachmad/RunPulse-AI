
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# =========================================================
# RUNPULSE AI - PERFORMANCE ANALYSIS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT_DIR / "notebooks" / "results" / "workout_performance_features.csv"


st.title("📊 Analisis Performa Lari")
st.caption(
    "Eksplorasi karakteristik workout, intensitas heart rate, "
    "kecepatan, dan durasi aktivitas."
)


# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_workouts():
    return pd.read_csv(DATA_PATH)


try:
    df = load_workouts()

except Exception as error:
    st.error(f"Gagal membaca dataset: {error}")
    st.stop()


required_columns = [
    "workout_id",
    "workout_type",
    "duration_min",
    "hr_mean",
    "hr_max",
    "speed_mean",
    "speed_std",
    "altitude_gain"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Kolom berikut tidak ditemukan: {missing}")
    st.stop()


# =========================================================
# FILTER
# =========================================================

st.subheader("Filter Analisis")

available_types = sorted(
    df["workout_type"].dropna().unique().tolist()
)

selected_types = st.multiselect(
    "Pilih jenis workout",
    options=available_types,
    default=available_types
)

min_duration = float(df["duration_min"].min())
max_duration = float(df["duration_min"].max())

duration_range = st.slider(
    "Rentang durasi workout (menit)",
    min_value=min_duration,
    max_value=max_duration,
    value=(min_duration, max_duration)
)

filtered = df[
    df["workout_type"].isin(selected_types)
    & df["duration_min"].between(
        duration_range[0],
        duration_range[1]
    )
].copy()


if filtered.empty:
    st.warning("Tidak ada data untuk filter yang dipilih.")
    st.stop()


# =========================================================
# KPI
# =========================================================

st.subheader("Ringkasan Hasil Filter")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Jumlah Workout", f"{len(filtered):,}")

c2.metric(
    "Rata-rata Durasi",
    f"{filtered['duration_min'].mean():.1f} menit"
)

c3.metric(
    "Rata-rata Heart Rate",
    f"{filtered['hr_mean'].mean():.1f} BPM"
)

c4.metric(
    "Rata-rata Speed",
    f"{filtered['speed_mean'].mean():.2f}"
)


# =========================================================
# ANALISIS DURASI DAN HEART RATE
# =========================================================

st.divider()
st.subheader("1. Hubungan Durasi dan Heart Rate")

fig_duration_hr = px.scatter(
    filtered,
    x="duration_min",
    y="hr_mean",
    color="workout_type",
    hover_data=["workout_id"],
    opacity=0.65,
    title="Durasi Workout vs Average Heart Rate"
)

fig_duration_hr.update_layout(
    template="plotly_dark",
    xaxis_title="Durasi (menit)",
    yaxis_title="Average Heart Rate (BPM)"
)

st.plotly_chart(
    fig_duration_hr,
    use_container_width=True
)


# =========================================================
# ANALISIS KECEPATAN
# =========================================================

st.divider()
st.subheader("2. Distribusi Kecepatan")

fig_speed = px.histogram(
    filtered,
    x="speed_mean",
    color="workout_type",
    marginal="box",
    opacity=0.75,
    title="Distribution of Average Workout Speed"
)

fig_speed.update_layout(
    template="plotly_dark",
    xaxis_title="Average Speed (dataset unit)",
    yaxis_title="Jumlah Workout"
)

st.plotly_chart(
    fig_speed,
    use_container_width=True
)


# =========================================================
# PERBANDINGAN JENIS WORKOUT
# =========================================================

st.divider()
st.subheader("3. Perbandingan Performa per Jenis Workout")

type_summary = (
    filtered
    .groupby("workout_type", as_index=False)
    .agg(
        total_workouts=("workout_id", "count"),
        average_duration=("duration_min", "mean"),
        average_hr=("hr_mean", "mean"),
        average_speed=("speed_mean", "mean"),
        average_altitude_gain=("altitude_gain", "mean")
    )
)

fig_type = px.bar(
    type_summary,
    x="workout_type",
    y="average_speed",
    color="workout_type",
    title="Average Speed by Workout Type",
    text_auto=".2f"
)

fig_type.update_layout(
    template="plotly_dark",
    showlegend=False,
    xaxis_title="Workout Type",
    yaxis_title="Average Speed (dataset unit)"
)

st.plotly_chart(
    fig_type,
    use_container_width=True
)


# =========================================================
# TABEL RINGKASAN
# =========================================================

st.divider()
st.subheader("4. Tabel Ringkasan Workout")

st.dataframe(
    type_summary.round(2),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Analisis ini menggambarkan pola performa dalam dataset, "
    "bukan diagnosis medis atau penilaian risiko cedera."
)
