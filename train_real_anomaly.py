import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
from sklearn.model_selection import train_test_split

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "ai4i2020.csv")

df = pd.read_csv(csv_path)

feature_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

normal_df = df[df["Machine failure"] == 0][feature_cols].astype(np.float32)
anomaly_df = df[df["Machine failure"] == 1][feature_cols].astype(np.float32)

X_normal = normal_df.to_numpy()
X_anomaly = anomaly_df.to_numpy()

X_train_raw, X_val_raw = train_test_split(X_normal, test_size=0.2, random_state=42)
x_min = X_train_raw.min(axis=0)
x_max = X_train_raw.max(axis=0)
denom = np.where((x_max - x_min) == 0.0, 1.0, (x_max - x_min))

def scale_x(arr):
    return (arr - x_min) / denom

X_train = scale_x(X_train_raw)
X_val = scale_x(X_val_raw)
X_anom = scale_x(X_anomaly)

tf.random.set_seed(42)
np.random.seed(42)

num_features = len(feature_cols)  # 5

model = Sequential([
    Input(shape=(num_features,)),
    Dense(8, activation="relu"),
    Dense(4, activation="relu"),
    Dense(8, activation="relu"),
    Dense(num_features, activation="linear"),
])

model.compile(optimizer="adam", loss="mse")
model.fit(
    X_train,
    X_train,
    validation_data=(X_val, X_val),
    epochs=40,
    batch_size=64,
    verbose=1,
)

val_pred = model.predict(X_val, verbose=0)
anom_pred = model.predict(X_anom, verbose=0)

val_mae = np.mean(np.abs(X_val - val_pred), axis=1)
anom_mae = np.mean(np.abs(X_anom - anom_pred), axis=1)

threshold = float(np.percentile(val_mae, 95) * 1.2)

print(f"\nEroare MAE normală (mediană): {np.median(val_mae):.5f} | P95: {np.percentile(val_mae, 95):.5f}")
print(f"Eroare MAE anomalii (mediană): {np.median(anom_mae):.5f}")
print(f"Prag recomandat pentru C++: {threshold:.5f}")

def fmt_array(arr, c_type, name):
    flat = np.asarray(arr).flatten()
    vals = ", ".join(f"{float(v):.6f}f" if c_type == "float" else str(int(v)) for v in flat)
    return f"static const {c_type} {name}[{flat.size}] = {{ {vals} }};\n"

header_path = os.path.join(script_dir, "model_weights.h")
with open(header_path, "w", encoding="utf-8") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
    f.write(f"#define NUM_FEATURES {num_features}\n")
    f.write(f"static const float ANOMALY_THRESHOLD = {threshold:.6f}f;\n\n")
    f.write("// Parametri normalizare Min-Max (calculati pe setul normal de antrenare)\n")
    f.write(fmt_array(x_min, "float", "FEAT_MIN"))
    f.write(fmt_array(denom, "float", "FEAT_RANGE"))
    f.write("\n")

    dense_idx = 0
    for layer in model.layers:
        w_list = layer.get_weights()
        if len(w_list) >= 2:
            w, b = w_list[0], w_list[1]
            f.write(f"// Dense {dense_idx}: in={w.shape[0]}, out={w.shape[1]}\n")
            f.write(fmt_array(w, "float", f"w_{dense_idx}"))
            f.write(fmt_array(b, "float", f"b_{dense_idx}"))
            f.write("\n")
            dense_idx += 1

    f.write("#endif // MODEL_WEIGHTS_H\n")

print(f"\nGenerat cu succes: {header_path}")