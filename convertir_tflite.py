import tensorflow as tf
import numpy as np

print("Cargando el cerebro original (.h5)...")
modelo = tf.keras.models.load_model("modelo_naranjas.h5")

# 1. Convertir el modelo al formato compacto de TensorFlow Lite
print("Comprimiendo la red neuronal...")
converter = tf.lite.TFLiteConverter.from_keras_model(modelo)
tflite_model = converter.convert()

# Guardamos la versión binaria por si acaso
with open("modelo_naranjas.tflite", "wb") as f:
    f.write(tflite_model)

print("¡Modelo comprimido con éxito!")

# 2. Traducir el modelo a lenguaje C++ para la ESP32
print("Traduciendo a lenguaje C++...")
def convertir_a_arreglo_c(bytes_data, nombre_variable):
    codigo_c = f"// Archivo auto-generado de TensorFlow Lite\n"
    codigo_c += f"const unsigned char {nombre_variable}[] = {{\n  "
    
    for i, byte in enumerate(bytes_data):
        codigo_c += f"0x{byte:02x}, "
        if (i + 1) % 12 == 0:
            codigo_c += "\n  "
            
    codigo_c += "\n};\n"
    codigo_c += f"const int {nombre_variable}_len = {len(bytes_data)};\n"
    return codigo_c

# Guardar el código C++ en un archivo .h (Header file)
texto_c = convertir_a_arreglo_c(tflite_model, "modelo_tflite")
with open("modelo_naranjas.h", "w") as f:
    f.write(texto_c)

print("\n" + "="*40)
print("¡MISIÓN CUMPLIDA!")
print("Revisa tu carpeta. Ahora tienes un archivo llamado 'modelo_naranjas.h'.")
print("Este archivo es literalmente tu IA escrita en código para Arduino/ESP32.")
print("="*40 + "\n")