import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import MinMaxScaler

np.random.seed(42)
normal_data = np.sin(np.linspace(0, 50, 1000)) + np.random.normal(0, 0.1, 1000)
normal_data = normal_data.reshape(-1, 1)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(normal_data)

model = Sequential([
    Dense(8, activation='relu', input_shape=(1,)),
    Dense(4, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='linear')
])

model.compile(optimizer='adam', loss='mse')
model.fit(X_train, X_train, epochs=50, batch_size=32, verbose=0)

print("Modelul a fost antrenat. Generăm fișierul C++ 'model_weights.h'...")

def np_to_c_array(arr, name):
    flat = arr.flatten()
    elements = ", ".join(f"{float(val):.6f}f" for val in flat)
    return f"const float {name}[{flat.size}] = {{ {elements} }};\n"

script_dir = os.path.dirname(os.path.abspath(__file__))
output_path = os.path.join(script_dir, "model_weights.h")

with open(output_path, "w") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
    
    for i, layer in enumerate(model.layers):
        weights = layer.get_weights()
        if len(weights) > 0:
            w, b = weights[0], weights[1]
            f.write(f"// Layer {i} ({layer.name})\n")
            f.write(np_to_c_array(w, f"layer_{i}_weights"))
            f.write(np_to_c_array(b, f"layer_{i}_biases"))
            f.write("\n")
            
    f.write("#endif // MODEL_WEIGHTS_H\n")

print(f"Fișierul a fost generat cu succes la: {output_path}")