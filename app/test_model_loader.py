
import numpy as np

from app.utils.model_loader import (
    load_runpulse_models,
    predict_speed
)


print("=== RUNPULSE AI - MODEL LOADER TEST ===")

# 1. Load model
models = load_runpulse_models()

print("\nMODEL BERHASIL DIMUAT")
print("LSTM:", models["lstm"].input_shape)
print("CNN :", models["cnn"].input_shape)

# 2. Buat input dummy untuk menguji bentuk input.
# Nilai dummy ini hanya untuk pemeriksaan teknis,
# bukan data prediksi pengguna sebenarnya.
dummy_input = np.zeros(
    (2, 30, 4),
    dtype=np.float32
)

# 3. Jalankan prediksi
result = predict_speed(dummy_input)

print("\nHASIL PREDIKSI DUMMY")

for name, values in result.items():
    print(name, values.shape)
    print(values)

# 4. Validasi output
assert len(result["lstm_raw"]) == 2
assert len(result["cnn_raw"]) == 2

assert np.isfinite(result["lstm_raw"]).all()
assert np.isfinite(result["cnn_raw"]).all()

assert (result["lstm_display"] >= 0).all()
assert (result["cnn_display"] >= 0).all()

print("\nSEMUA PENGUJIAN BERHASIL!")
