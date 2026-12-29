
import streamlit as st
import plotly.express as px

from app.utils.data_loader import load_workout_data, load_model_results


st.set_page_config(
    page_title="RunPulse AI",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================
# THEME
# =========================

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
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #F8FAFC;
}
.subtitle {
    color: #94A3B8;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)


# =========================
# LOAD DATA
# =========================

try:
    workouts = load_workout_data()
    model_results = load_model_results()
except Exception as error:
    st.error(f"Gagal memuat data aplikasi: {error}")
    st.stop()


# =========================
# SIDEBAR FILTER
# =========================

with st.sidebar:
    st.markdown("## 🏃 RunPulse AI")
    st.caption("Running Performance & Endurance Analysis")
    st.divider()

    st.markdown("### Filter Dashboard")

    split_options = ["train", "validation", "test"]
    selected_splits = st.multiselect(
        "Data split",
        split_options,
        default=split_options,
    )

    workout_options = sorted(workouts["workout_type"].unique())
    selected_types = st.multiselect(
        "Workout type",
        workout_options,
        default=workout_options,
    )

    st.divider()
    st.caption("UAP Pembelajaran Mesin | 2026")


filtered = workouts[
    workouts["split"].isin(selected_splits)
    & workouts["workout_type"].isin(selected_types)
].copy()

if filtered.empty:
    st.warning("Tidak ada workout yang sesuai dengan filter.")
    st.stop()


# =========================
# HEADER
# =========================

st.markdown(
    '<div class="main-title">RUNPULSE AI</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="subtitle">'
    'Intelligent Running Performance & Endurance Analysis'
    '</div>',
    unsafe_allow_html=True,
)

st.info(
    "Platform analisis performa dan endurance workout "
    "serta prediksi kecepatan menggunakan Deep Learning."
)


# =========================
# KPI
# =========================

total_workouts = len(filtered)
total_users = filtered["user_id"].nunique()
avg_hr = filtered["hr_mean"].mean()
avg_speed = filtered["speed_mean"].mean()
avg_duration = filtered["duration_min"].mean()

c1, c2, c3, c4 = st.columns(4)

c1.metric("Workout Records", f"{total_workouts:,}")
c2.metric("Unique Users", f"{total_users:,}")
c3.metric(
    "Average Heart Rate",
    f"{avg_hr:.1f} BPM" if avg_hr == avg_hr else "N/A",
)
c4.metric(
    "Average Speed",
    f"{avg_speed:.2f}" if avg_speed == avg_speed else "N/A",
)

st.metric(
    "Average Workout Duration",
    f"{avg_duration:.1f} minutes"
    if avg_duration == avg_duration else "N/A",
)


# =========================
# WORKOUT DISTRIBUTION
# =========================

st.subheader("Workout Overview")

left, right = st.columns(2)

with left:
    distribution = (
        filtered["workout_type"]
        .value_counts()
        .rename_axis("Workout Type")
        .reset_index(name="Records")
    )

    fig = px.pie(
        distribution,
        names="Workout Type",
        values="Records",
        hole=0.55,
        title="Workout Type Distribution",
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

with right:
    scatter_data = filtered.dropna(
        subset=["hr_mean", "speed_mean"]
    )

    fig = px.scatter(
        scatter_data.sample(
            n=min(4000, len(scatter_data)),
            random_state=42,
        ) if len(scatter_data) else scatter_data,
        x="hr_mean",
        y="speed_mean",
        color="workout_type",
        hover_data=["user_id", "duration_min", "split"],
        title="Heart Rate vs Speed",
        labels={
            "hr_mean": "Average Heart Rate (BPM)",
            "speed_mean": "Average Speed (dataset unit)",
            "workout_type": "Workout Type",
        },
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)


# =========================
# PERFORMANCE ANALYSIS
# =========================

st.subheader("Performance & Endurance Indicators")

left, right = st.columns(2)

with left:
    fig = px.histogram(
        filtered.dropna(subset=["duration_min"]),
        x="duration_min",
        color="workout_type",
        nbins=35,
        title="Workout Duration Distribution",
        labels={"duration_min": "Duration (minutes)"},
    )
    fig.update_layout(template="plotly_dark")
    st.plotly_chart(fig, use_container_width=True)

with right:
    if "altitude_gain" in filtered.columns:
        fig = px.scatter(
            filtered.dropna(
                subset=["altitude_gain", "speed_mean"]
            ),
            x="altitude_gain",
            y="speed_mean",
            color="workout_type",
            title="Altitude Gain vs Average Speed",
            labels={
                "altitude_gain": "Altitude Gain",
                "speed_mean": "Average Speed (dataset unit)",
            },
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)


# =========================
# MODEL SUMMARY
# =========================

st.subheader("Deep Learning Model Comparison")
st.caption("Evaluasi model pada data test dalam skala target asli.")

st.dataframe(
    model_results.round(5),
    use_container_width=True,
    hide_index=True,
)

st.caption(
    "Catatan: nilai kecepatan menggunakan satuan sebagaimana "
    "tersimpan pada dataset."
)

with st.expander("Lihat data workout yang sedang ditampilkan"):
    columns_to_show = [
        column for column in [
            "workout_id",
            "user_id",
            "workout_type",
            "duration_min",
            "hr_mean",
            "speed_mean",
            "altitude_gain",
            "split",
        ]
        if column in filtered.columns
    ]

    st.dataframe(
        filtered[columns_to_show].head(500),
        use_container_width=True,
        hide_index=True,
    )

st.divider()
st.caption("RunPulse AI | Ujian Akhir Pembelajaran Mesin | 2026")
