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

print("Antrenarea rețelei neuronale...")
model.fit(X_train, X_train, epochs=50, batch_size=32, verbose=1)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

with open('anomaly_model.tflite', 'wb') as f:
    f.write(tflite_model)

print("Modelul a fost antrenat și salvat cu succes ca 'anomaly_model.tflite'!")

with open("model_weights.h", "w") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
    for i, layer in enumerate(model.layers):
        weights = layer.get_weights()
        if len(weights) > 0:
            w, b = weights[0], weights[1]
            f.write(f"// Layer {i} weights ({w.shape}) and biases ({b.shape})\n")
            # Aici putem genera array-urile C
    f.write("\n#endif // MODEL_WEIGHTS_H\n")