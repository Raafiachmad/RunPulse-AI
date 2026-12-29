
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# =====================================================
# RUNPULSE AI - EVALUASI MODEL
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT_DIR / "notebooks" / "results"

METRIC_PATH = RESULT_DIR / "model_comparison.csv"
PREDICTION_PATH = RESULT_DIR / "test_predictions.csv"


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Evaluasi Model | RunPulse AI",
    page_icon="📊",
    layout="wide",
)


# =====================================================
# STYLE
# =====================================================

st.markdown("""
<style>
.stApp {
    background-color: #0B1220;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background-color: #111C30;
}
div[data-testid="stMetric"] {
    background-color: #16243A;
    border: 1px solid #263A56;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# LOAD EVALUATION DATA
# =====================================================

@st.cache_data
def load_evaluation_data():

    if not METRIC_PATH.exists():
        raise FileNotFoundError(
            f"File metrik tidak ditemukan: {METRIC_PATH}"
        )

    if not PREDICTION_PATH.exists():
        raise FileNotFoundError(
            f"File prediksi tidak ditemukan: {PREDICTION_PATH}"
        )

    metrics = pd.read_csv(METRIC_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    required_metric_columns = [
        "Model", "MAE", "RMSE", "R2"
    ]

    required_prediction_columns = [
        "actual_speed",
        "lstm_predicted_speed",
        "cnn_predicted_speed",
    ]

    missing_metrics = [
        col for col in required_metric_columns
        if col not in metrics.columns
    ]

    missing_predictions = [
        col for col in required_prediction_columns
        if col not in predictions.columns
    ]

    if missing_metrics:
        raise ValueError(
            f"Kolom metrik tidak lengkap: {missing_metrics}"
        )

    if missing_predictions:
        raise ValueError(
            f"Kolom prediksi tidak lengkap: {missing_predictions}"
        )

    return metrics, predictions


try:
    metrics, predictions = load_evaluation_data()

except Exception as error:
    st.error(f"Gagal memuat hasil evaluasi: {error}")
    st.stop()


# =====================================================
# VALIDATE VALUES
# =====================================================

if predictions.empty:
    st.error("File prediksi test tidak memiliki data.")
    st.stop()

if predictions[
    [
        "actual_speed",
        "lstm_predicted_speed",
        "cnn_predicted_speed",
    ]
].isna().any().any():
    st.error("Data evaluasi mengandung nilai kosong.")
    st.stop()


# =====================================================
# HEADER
# =====================================================

st.title("📊 Evaluasi Model Deep Learning")

st.caption(
    "Perbandingan performa LSTM dan 1D-CNN "
    "berdasarkan hasil prediksi pada data test."
)

st.info(
    "Evaluasi ini menggunakan hasil prediksi dari data test "
    "yang telah disimpan pada tahap eksperimen model."
)


# =====================================================
# OVERVIEW
# =====================================================

st.subheader("Ringkasan Evaluasi")

total_test = len(predictions)

best_model_row = metrics.loc[
    metrics["MAE"].idxmin()
]

col1, col2, col3 = st.columns(3)

col1.metric(
    "Jumlah Prediksi Test",
    f"{total_test:,}",
)

col2.metric(
    "Model dengan MAE Terendah",
    str(best_model_row["Model"]),
)

col3.metric(
    "MAE Terbaik",
    f'{best_model_row["MAE"]:.6f}',
)


# =====================================================
# MODEL COMPARISON
# =====================================================

st.subheader("1. Perbandingan Kinerja Model")

st.caption(
    "MAE dan RMSE mengukur besar kesalahan prediksi. "
    "Nilai yang lebih rendah lebih baik. R² yang mendekati 1 "
    "menunjukkan kecocokan prediksi yang lebih tinggi."
)

display_metrics = metrics.copy()

for col in ["MAE", "RMSE", "R2"]:
    display_metrics[col] = display_metrics[col].astype(float)

st.dataframe(
    display_metrics.style.format({
        "MAE": "{:.6f}",
        "RMSE": "{:.6f}",
        "R2": "{:.6f}",
    }),
    use_container_width=True,
    hide_index=True,
)


# =====================================================
# RECOMPUTE METRICS FROM TEST PREDICTIONS
# =====================================================

actual = predictions["actual_speed"].to_numpy(
    dtype=float
)

model_columns = {
    "LSTM": "lstm_predicted_speed",
    "1D-CNN": "cnn_predicted_speed",
}

recomputed = []

for model_name, prediction_column in model_columns.items():

    predicted = predictions[prediction_column].to_numpy(
        dtype=float
    )

    recomputed.append({
        "Model": model_name,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    })

recomputed_df = pd.DataFrame(recomputed)

st.markdown("**Validasi ulang metrik dari file test_predictions.csv**")

st.dataframe(
    recomputed_df.style.format({
        "MAE": "{:.6f}",
        "RMSE": "{:.6f}",
        "R2": "{:.6f}",
    }),
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Metrik dihitung ulang dari kolom actual_speed dan "
    "prediksi masing-masing model untuk memeriksa konsistensi "
    "hasil evaluasi yang tersimpan."
)


# =====================================================
# METRIC CHART
# =====================================================

st.subheader("2. Visualisasi Perbandingan Metrik")

metric_choice = st.selectbox(
    "Pilih metrik yang ingin dibandingkan",
    ["MAE", "RMSE", "R2"],
)

fig_metric = px.bar(
    recomputed_df,
    x="Model",
    y=metric_choice,
    color="Model",
    text_auto=".5f",
    title=f"Perbandingan {metric_choice} LSTM dan 1D-CNN",
)

fig_metric.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0B1220",
    plot_bgcolor="#0B1220",
    showlegend=False,
    yaxis_title=metric_choice,
)

st.plotly_chart(
    fig_metric,
    use_container_width=True,
)


# =====================================================
# SELECT MODEL FOR DETAILED ANALYSIS
# =====================================================

st.subheader("3. Analisis Detail Prediksi")

selected_model = st.selectbox(
    "Pilih model",
    ["LSTM", "1D-CNN"],
)

selected_column = model_columns[selected_model]

selected_prediction = predictions[
    selected_column
].to_numpy(dtype=float)

residual = actual - selected_prediction

mae = mean_absolute_error(
    actual,
    selected_prediction,
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        selected_prediction,
    )
)

r2 = r2_score(
    actual,
    selected_prediction,
)

c1, c2, c3 = st.columns(3)

c1.metric("MAE", f"{mae:.6f}")
c2.metric("RMSE", f"{rmse:.6f}")
c3.metric("R²", f"{r2:.6f}")


# =====================================================
# SAMPLE SIZE CONTROL
# =====================================================

sample_size = st.slider(
    "Jumlah titik yang ditampilkan pada grafik",
    min_value=500,
    max_value=min(10000, total_test),
    value=min(3000, total_test),
    step=500,
)

rng = np.random.default_rng(42)

sample_indices = np.sort(
    rng.choice(
        total_test,
        size=min(sample_size, total_test),
        replace=False,
    )
)

sample_actual = actual[sample_indices]
sample_predicted = selected_prediction[sample_indices]


# =====================================================
# ACTUAL VS PREDICTED
# =====================================================

fig_scatter = go.Figure()

fig_scatter.add_trace(
    go.Scatter(
        x=sample_actual,
        y=sample_predicted,
        mode="markers",
        name="Prediksi",
        marker=dict(
            size=5,
            opacity=0.55,
        ),
    )
)

minimum_value = float(
    min(sample_actual.min(), sample_predicted.min())
)

maximum_value = float(
    max(sample_actual.max(), sample_predicted.max())
)

fig_scatter.add_trace(
    go.Scatter(
        x=[minimum_value, maximum_value],
        y=[minimum_value, maximum_value],
        mode="lines",
        name="Prediksi ideal",
        line=dict(
            dash="dash",
            width=2,
        ),
    )
)

fig_scatter.update_layout(
    title=f"Aktual vs Prediksi - {selected_model}",
    xaxis_title="Kecepatan Aktual",
    yaxis_title="Kecepatan Prediksi",
    template="plotly_dark",
    paper_bgcolor="#0B1220",
    plot_bgcolor="#0B1220",
)

st.plotly_chart(
    fig_scatter,
    use_container_width=True,
)


# =====================================================
# ERROR DISTRIBUTION
# =====================================================

fig_error = px.histogram(
    x=residual,
    nbins=60,
    title=f"Distribusi Error Prediksi - {selected_model}",
    labels={
        "x": "Error (Aktual - Prediksi)",
        "count": "Jumlah",
    },
)

fig_error.add_vline(
    x=0,
    line_dash="dash",
    line_width=2,
)

fig_error.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0B1220",
    plot_bgcolor="#0B1220",
)

st.plotly_chart(
    fig_error,
    use_container_width=True,
)


# =====================================================
# ERROR INTERPRETATION
# =====================================================

st.subheader("4. Interpretasi Hasil")

mean_error = float(np.mean(residual))
median_error = float(np.median(residual))

col1, col2 = st.columns(2)

col1.metric(
    "Rata-rata Error Bertanda",
    f"{mean_error:.6f}",
)

col2.metric(
    "Median Error Bertanda",
    f"{median_error:.6f}",
)

if mean_error > 0:
    st.write(
        "Secara rata-rata, nilai aktual lebih tinggi daripada "
        "hasil prediksi. Model cenderung melakukan prediksi "
        "lebih rendah pada data yang dievaluasi."
    )
elif mean_error < 0:
    st.write(
        "Secara rata-rata, nilai prediksi lebih tinggi daripada "
        "nilai aktual. Model cenderung melakukan prediksi "
        "lebih tinggi pada data yang dievaluasi."
    )
else:
    st.write(
        "Rata-rata error bertanda berada di sekitar nol."
    )

st.caption(
    "Interpretasi rata-rata error merupakan gambaran umum, "
    "bukan jaminan bahwa arah kesalahan sama pada setiap sampel."
)


# =====================================================
# DOWNLOAD
# =====================================================

st.subheader("5. Unduh Hasil Evaluasi")

download_df = predictions.copy()

st.download_button(
    "⬇️ Unduh seluruh hasil prediksi test",
    data=download_df.to_csv(index=False).encode("utf-8"),
    file_name="runpulse_test_predictions.csv",
    mime="text/csv",
    use_container_width=True,
)


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "RunPulse AI | Ujian Akhir Pembelajaran Mesin | 2026"
)

