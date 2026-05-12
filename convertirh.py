import tensorflow as tf
import os

# 1. Cargar tu modelo de Keras
model = tf.keras.models.load_model('modelo_naranjas.h5')

# 2. Convertirlo a formato TensorFlow Lite (Optimizado para microchips)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# 3. Guardar el archivo temporal
with open("model.tflite", "wb") as f:
    f.write(tflite_model)

# 4. Función para convertir a C Header (.h)
def hex_to_c_array(hex_data, var_name):
    out = [f'unsigned char {var_name}[] = {{']
    for i, val in enumerate(hex_data):
        if i % 12 == 0: out.append('\n    ')
        out.append(f'0x{val:02x}, ')
    out.append('\n};\n')
    out.append(f'unsigned int {var_name}_len = {len(hex_data)};')
    return "".join(out)

# Leer y convertir
with open("model.tflite", "rb") as f:
    data = f.read()

header_content = """// Archivo generado automaticamente
#ifndef MODELO_NARANJAS_H
#define MODELO_NARANJAS_H

""" + hex_to_c_array(data, "modelo_tflite") + """

#endif"""

with open("modelo_naranjas.h", "w") as f:
    f.write(header_content)

print("¡Archivo modelo_naranjas.h creado con éxito!")