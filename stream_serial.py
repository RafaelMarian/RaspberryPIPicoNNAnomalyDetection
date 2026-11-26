import os
import time
import pandas as pd
import serial

PORT = "COM13"       # Schimbă aici cu portul COM curent al plăcii Pico
BAUD = 115200
NUM_SAMPLES = 20     # Câte rânduri de test să trimită

script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "ai4i2020.csv")

feature_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

df = pd.read_csv(csv_path)

df_norm = df[df["Machine failure"] == 0].sample(n=12, random_state=42)
df_fail = df[df["Machine failure"] == 1].sample(n=8, random_state=42)
test_df = pd.concat([df_norm, df_fail]).sample(frac=1.0, random_state=42).reset_index(drop=True)

print(f"Deschid portul {PORT} la {BAUD} baud...")
with serial.Serial(PORT, BAUD, timeout=2.0) as ser:
    time.sleep(1.5)
    ser.reset_input_buffer()

    for idx, row in test_df.iterrows():
        vals = [float(row[col]) for col in feature_cols]
        gt_fail = int(row["Machine failure"])
        payload = ",".join(f"{v:.4f}" for v in vals) + "\n"

        ser.write(payload.encode("utf-8"))
        resp = ser.readline().decode("utf-8", errors="replace").strip()

        gt_label = "FAIL(1)" if gt_fail == 1 else "OK(0)"
        print(f"[{idx:02d}] CSV={gt_label} | Sent=[{vals[0]:.1f}, {vals[1]:.1f}, {vals[2]:.0f}, {vals[3]:.1f}, {vals[4]:.0f}] -> Pico: {resp}")
        time.sleep(0.5)
        