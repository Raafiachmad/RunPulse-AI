
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.utils.model_loader import load_runpulse_models, predict_speed


# =====================================================
# KONFIGURASI
# =====================================================

st.set_page_config(
    page_title="Prediksi Kecepatan | RunPulse AI",
    page_icon="🏃",
    layout="wide",
)

FEATURES = [
    "heart_rate",
    "speed",
    "altitude",
    "delta_seconds",
]

WINDOW_SIZE = 30


# =====================================================
# STYLE
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #0B1220;
    color: #F1F5F9;
}
[data-testid="stSidebar"] {
    background: #111C30;
}
div[data-testid="stMetric"] {
    background: #16243A;
    border: 1px solid #263A56;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.title("🏃 Prediksi Kecepatan")
st.caption(
    "Prediksi kecepatan pada timestep berikutnya "
    "menggunakan LSTM dan 1D-CNN."
)

st.info(
    "Masukkan 30 timestep terakhir yang berurutan. "
    "Model akan memproses empat fitur dan menghasilkan "
    "prediksi kecepatan untuk titik berikutnya."
)


# =====================================================
# LOAD MODEL DAN SCALER
# =====================================================

try:
    model_bundle = load_runpulse_models()
    scaler = model_bundle["scaler"]

except Exception as error:
    st.error(f"Model atau scaler gagal dimuat: {error}")
    st.stop()


# =====================================================
# INPUT DATA
# =====================================================

st.subheader("1. Masukkan data urutan workout")

st.markdown(
    "Unggah CSV dengan tepat 30 baris dan kolom "
    "`heart_rate`, `speed`, `altitude`, `delta_seconds`. "
    "Jika tidak mengunggah file, kamu dapat mengedit tabel."
)

uploaded_file = st.file_uploader(
    "Unggah data CSV (opsional)",
    type=["csv"],
    help="CSV harus berisi 30 timestep dan empat kolom fitur.",
)


# Nilai awal menggunakan rata-rata data training.
default_values = {
    "heart_rate": float(scaler["feature_mean"][0]),
    "speed": float(scaler["feature_mean"][1]),
    "altitude": float(scaler["feature_mean"][2]),
    "delta_seconds": float(scaler["feature_mean"][3]),
}

default_df = pd.DataFrame(
    [default_values.copy() for _ in range(WINDOW_SIZE)]
)


# Baca CSV atau gunakan data awal.
if uploaded_file is not None:
    try:
        uploaded_df = pd.read_csv(uploaded_file)

        missing = [
            col for col in FEATURES
            if col not in uploaded_df.columns
        ]

        if missing:
            st.error(f"Kolom CSV belum lengkap: {missing}")
            st.stop()

        input_df = uploaded_df[FEATURES].copy()

    except Exception as error:
        st.error(f"CSV tidak dapat dibaca: {error}")
        st.stop()

else:
    input_df = default_df.copy()


st.markdown("**Tabel input 30 timestep**")

edited_df = st.data_editor(
    input_df,
    num_rows="fixed",
    use_container_width=True,
    hide_index=False,
    key="runpulse_sequence_editor",
    column_config={
        "heart_rate": st.column_config.NumberColumn(
            "Heart Rate (BPM)",
            format="%.3f",
        ),
        "speed": st.column_config.NumberColumn(
            "Speed (dataset unit)",
            format="%.5f",
        ),
        "altitude": st.column_config.NumberColumn(
            "Altitude",
            format="%.3f",
        ),
        "delta_seconds": st.column_config.NumberColumn(
            "Delta Seconds",
            format="%.3f",
        ),
    },
)

st.caption(
    "Baris pertama adalah timestep paling awal dan "
    "baris terakhir adalah timestep paling baru."
)


# =====================================================
# VALIDASI DAN PREDIKSI
# =====================================================

st.subheader("2. Jalankan prediksi")

if len(edited_df) != WINDOW_SIZE:
    st.warning(
        f"Data harus tepat {WINDOW_SIZE} baris. "
        f"Saat ini terdapat {len(edited_df)} baris."
    )

if st.button(
    "🔮 Prediksi dengan LSTM dan 1D-CNN",
    type="primary",
    use_container_width=True,
):

    try:
        # Pastikan urutan fitur sesuai model.
        values = edited_df[FEATURES].apply(
            pd.to_numeric,
            errors="coerce",
        ).to_numpy(dtype=np.float32)

        if values.shape != (WINDOW_SIZE, len(FEATURES)):
            raise ValueError(
                "Bentuk data harus tepat (30, 4)."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Data mengandung nilai kosong, NaN, atau infinity."
            )

        if np.any(values[:, 0] <= 0):
            raise ValueError(
                "Heart rate harus lebih besar dari 0."
            )

        if np.any(values[:, 1] < 0):
            raise ValueError(
                "Speed tidak boleh negatif."
            )

        if np.any(values[:, 3] <= 0):
            raise ValueError(
                "Delta seconds harus lebih besar dari 0."
            )

        # Normalisasi menggunakan parameter train-only.
        mean = np.asarray(
            scaler["feature_mean"],
            dtype=np.float32,
        )

        std = np.asarray(
            scaler["feature_std"],
            dtype=np.float32,
        )

        if np.any(std == 0):
            raise ValueError(
                "Scaler memiliki standar deviasi nol."
            )

        normalized_values = (values - mean) / std

        # Jalankan dua model yang sudah dilatih.
        predictions = predict_speed(normalized_values)

        lstm_speed = float(
            predictions["lstm_display"][0]
        )

        cnn_speed = float(
            predictions["cnn_display"][0]
        )

        # Simpan hasil dalam session state agar tetap tampil.
        st.session_state["runpulse_prediction"] = {
            "lstm": lstm_speed,
            "cnn": cnn_speed,
            "input": values.tolist(),
        }

        st.success("Prediksi kedua model berhasil dijalankan!")

    except Exception as error:
        st.error(f"Prediksi gagal: {error}")


# =====================================================
# HASIL PREDIKSI
# =====================================================

result = st.session_state.get("runpulse_prediction")

if result is not None:

    st.subheader("3. Hasil prediksi")

    lstm_speed = result["lstm"]
    cnn_speed = result["cnn"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Prediksi LSTM",
        f"{lstm_speed:.4f}",
        help="Prediksi kecepatan pada timestep berikutnya.",
    )

    col2.metric(
        "Prediksi 1D-CNN",
        f"{cnn_speed:.4f}",
        help="Prediksi kecepatan pada timestep berikutnya.",
    )

    col3.metric(
        "Selisih Prediksi",
        f"{abs(lstm_speed - cnn_speed):.4f}",
        help="Nilai absolut selisih kedua prediksi.",
    )

    # Grafik 30 titik input dan prediksi titik berikutnya.
    sequence = np.asarray(
        result["input"],
        dtype=np.float32,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(range(1, WINDOW_SIZE + 1)),
            y=sequence[:, 1],
            mode="lines+markers",
            name="Kecepatan input",
            line=dict(width=2),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[WINDOW_SIZE + 1],
            y=[lstm_speed],
            mode="markers",
            name="Prediksi LSTM",
            marker=dict(size=13, symbol="star"),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[WINDOW_SIZE + 1],
            y=[cnn_speed],
            mode="markers",
            name="Prediksi 1D-CNN",
            marker=dict(size=13, symbol="diamond"),
        )
    )

    fig.update_layout(
        title="Kecepatan 30 Timestep dan Prediksi Berikutnya",
        xaxis_title="Timestep",
        yaxis_title="Speed (dataset unit)",
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        hovermode="x unified",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Titik prediksi merupakan estimasi kecepatan pada "
        "timestep berikutnya, bukan nilai aktual."
    )

    # Download hasil prediksi.
    result_df = pd.DataFrame({
        "Model": ["LSTM", "1D-CNN"],
        "Predicted Speed": [lstm_speed, cnn_speed],
    })

    st.download_button(
        "⬇️ Unduh hasil prediksi CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="runpulse_prediction.csv",
        mime="text/csv",
        use_container_width=True,
    )
