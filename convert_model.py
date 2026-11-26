with open("anomaly_model.tflite", "rb") as f:
    model_bytes = f.read()

header_content = "#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n"
header_content += f"const unsigned int g_model_len = {len(model_bytes)};\n"
header_content += "const unsigned char g_model[] = {\n"
header_content += ", ".join([hex(b) for b in model_bytes])
header_content += "\n};\n\n#endif // MODEL_DATA_H\n"

with open("model_data.h", "w") as f:
    f.write(header_content)

print("Fișierul 'model_data.h' a fost generat cu succes!")