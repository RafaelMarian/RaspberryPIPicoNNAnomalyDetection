[readme_md.md](https://github.com/user-attachments/files/35474107/readme_md.md)
# Edge AI Predictive Maintenance on Raspberry Pi Pico (RP2040)

An end-to-end **Edge AI / Anomaly Detection** pipeline running on a **Raspberry Pi Pico (RP2040)** in C/C++ using the **Pico SDK**, trained on the **AI4I 2020 Predictive Maintenance** dataset.

The system trains a lightweight **Autoencoder (`5 -> 8 -> 4 -> 8 -> 5`)** exclusively on normal machine operation data (`Machine failure == 0`), exports the trained weights and normalization parameters into a static C++ header (`model_weights.h`), and executes real-time inference on the microcontroller over USB Serial.

---

## System Architecture

```text
[ai4i2020.csv]
      │
      ▼
[train_real_anomaly.py]  (Python: Pandas, NumPy, Scikit-Learn, TensorFlow)
  • Filters normal operation samples (Machine failure == 0)
  • Computes Min-Max scaling parameters (FEAT_MIN, FEAT_RANGE)
  • Trains Autoencoder (5-8-4-8-5) & calibrates ANOMALY_THRESHOLD
      │
      ▼
[model_weights.h]        (Static C++ header: weights, biases, scaling, threshold)
      │
      ▼
[main.cpp + Pico SDK]    (Compiled with CMake / ARM GCC -> .uf2 firmware on RP2040)
  • Receives 5-feature CSV rows over USB Serial (115200 baud)
  • Runs forward pass on stack (zero dynamic allocation)
  • Computes reconstruction MAE, toggles onboard LED, returns latency & status
      ▲
      │  USB Serial (COM)
[stream_serial.py]       (Streams real OK/FAIL samples from PC and logs responses)
```

---

## Repository Structure

```text
├── CMakeLists.txt           # CMake build configuration for Pico SDK & executable target
├── pico_sdk_import.cmake    # Pico SDK integration helper
├── ai4i2020.csv             # AI4I 2020 Predictive Maintenance dataset
├── train_real_anomaly.py    # Data preprocessing, Autoencoder training & C++ header export
├── model_weights.h          # Auto-generated C++ header with weights, biases & scaling constants
├── main.cpp                 # RP2040 firmware: serial parser, Min-Max scaling, inference & GPIO LED
└── stream_serial.py         # PC-side serial test script streaming real CSV samples to Pico
```

---

## Hardware & Toolchain

* **Microcontroller:** Raspberry Pi Pico (RP2040, Dual-Core ARM Cortex-M0+, 264 KB SRAM)
* **Firmware Toolchain:** C/C++17, Raspberry Pi Pico SDK, CMake, Ninja, `arm-none-eabi-gcc`
* **ML & Host Scripting:** Python 3 (`venv`), `tensorflow`, `scikit-learn`, `pandas`, `numpy`, `pyserial`
* **Communication Interface:** USB CDC Serial (`115200` baud)

---

## Model & Inference Details

* **Input Features (`NUM_FEATURES = 5`):**
  1. `Air temperature [K]`
  2. `Process temperature [K]`
  3. `Rotational speed [rpm]`
  4. `Torque [Nm]`
  5. `Tool wear [min]`
* **Preprocessing:** Min-Max normalization fitted strictly on the normal training split (`80%` of `Machine failure == 0` rows) to avoid data leakage:
  $$x_{\text{norm}, i} = \frac{x_{\text{raw}, i} - \text{FEAT\_MIN}_i}{\text{FEAT\_RANGE}_i}$$
* **Network Architecture:**
  * `Input(5)` $\rightarrow$ `Dense(8, ReLU)` $\rightarrow$ `Dense(4, ReLU)` (bottleneck) $\rightarrow$ `Dense(8, ReLU)` $\rightarrow$ `Dense(5, Linear)`
  * Total trainable parameters: **133** (`40 + 8 + 32 + 4 + 32 + 8 + 40 + 5`)
* **Anomaly Criterion:**
  * Reconstruction error is measured using Mean Absolute Error ($\text{MAE}$):
    $$\text{MAE} = \frac{1}{5} \sum_{i=0}^{4} |x_{\text{norm}, i} - \hat{x}_i|$$
  * If $\text{MAE} > \text{ANOMALY\_THRESHOLD}$ (`0.056040f`, calibrated at $1.2 \times 95\text{th}$ percentile of validation $\text{MAE}$), the sample is flagged as `ANOMALIE` and the onboard LED (`PICO_DEFAULT_LED_PIN`) turns **ON**.

---

## How to Build and Run

### 1. Train the Model & Generate `model_weights.h`

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install numpy pandas scikit-learn tensorflow pyserial
python .\train_real_anomaly.py
```

### 2. Build and Flash Firmware to Raspberry Pi Pico

1. Open the project folder in **VS Code** with the **Raspberry Pi Pico** extension configured.
2. Build the CMake target (`Compile Project`) to generate the `.uf2` binary inside `build/`.
3. Put the Pico into **BOOTSEL** mode and flash the generated `.uf2` file onto the board.

### 3. Stream Real Samples over USB Serial

Ensure no other Serial Monitor is holding the COM port, update `PORT` in `stream_serial.py` if needed, and run:

```powershell
python .\stream_serial.py
```

---

## Measured Hardware Results

Tested on 20 mixed samples (`12 x OK(0)` and `8 x FAIL(1)`) streamed from `ai4i2020.csv` to the RP2040 at `115200` baud:

* **Inference Latency:** **~240–250 µs** per sample (steady-state execution measured on-device via `time_us_32()`).
* **Memory Footprint:** Zero heap allocation (`malloc`/`new`) inside the inference loop; all intermediate layer buffers (`h1[8]`, `h2[4]`, `h3[8]`, `x_hat[5]`) reside on the stack.
* **Sample Output:**
  ```text
  [00] CSV=OK(0)   | Sent=[301.0, 310.9, 1473, 44.2, 116] -> Pico: RES #0  | MAE=0.00424 | THR=0.05604 | 518 us | NORMAL
  [07] CSV=OK(0)   | Sent=[302.2, 311.5, 1482, 42.6, 16]  -> Pico: RES #7  | MAE=0.00574 | THR=0.05604 | 247 us | NORMAL
  [08] CSV=FAIL(1) | Sent=[302.4, 310.2, 1351, 45.1, 168] -> Pico: RES #8  | MAE=0.05938 | THR=0.05604 | 242 us | ANOMALIE
  [15] CSV=FAIL(1) | Sent=[300.6, 311.9, 1372, 60.1, 212] -> Pico: RES #15 | MAE=0.05405 | THR=0.05604 | 249 us | NORMAL
  ```

---

## Engineering Observations & Limitations

* **Unsupervised Boundary Trade-off:** Because the autoencoder is trained strictly on normal rows (`Machine failure == 0`) using static 5-feature snapshots, extreme normal operating points (e.g., high tool wear) can push $\text{MAE}$ toward `0.03–0.04`, while certain subtle failure modes remain below the `0.05604` threshold.
* **Future Improvements:**
  * Add domain-engineered features (e.g., temperature difference $\Delta T = T_{\text{process}} - T_{\text{air}}$ and mechanical power $P = \tau \cdot \omega$).
  * Evaluate supervised lightweight classifiers or int8 quantization (`CMSIS-NN` / `TFLite Micro`) for comparison.

---

## Resume / CV Summary

* **Edge AI Anomaly Detection on RP2040 (C++, Python, Pico SDK, CMake):** Built an end-to-end predictive maintenance pipeline deploying a `5-8-4-8-5` Autoencoder trained on the AI4I 2020 dataset onto a Raspberry Pi Pico; exported static weights/normalization parameters to C++ and achieved **~245 µs** deterministic on-device inference over USB Serial with GPIO alert signaling.
