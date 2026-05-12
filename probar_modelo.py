import tensorflow as tf
import numpy as np

print("Despertando a la IA...")
# 1. Cargar el cerebro que acabas de entrenar
modelo = tf.keras.models.load_model("modelo_naranjas.h5")

# 2. Cargar tu foto de prueba
ruta_imagen = "prueba.jpg"  # Asegúrate de que el nombre coincida exactamente

# La encogemos al mismo tamaño con el que estudió (60x60 píxeles)
img = tf.keras.utils.load_img(ruta_imagen, target_size=(60, 60))

# 3. Convertir la imagen a matemáticas
img_array = tf.keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) # Agregamos una dimensión extra para que TensorFlow no se queje

# 4. El Veredicto
print("Analizando los píxeles...")
prediccion = modelo.predict(img_array)
resultado_numerico = prediccion[0][0]

print("\n" + "="*30)
print(f"Probabilidad matemática: {resultado_numerico:.4f}")

# El límite es 0.5. Como las carpetas eran 'buenas' (0) y 'verdes' (1):
if resultado_numerico < 0.5:
    print("🤖 La IA dice que la naranja está: BUENA / MADURA 🍊")
else:
    print("🤖 La IA dice que la naranja está: VERDE 🍏")
print("="*30 + "\n")