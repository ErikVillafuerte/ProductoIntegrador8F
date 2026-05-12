import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

print("Cargando el cerebro de la IA...")
modelo = tf.keras.models.load_model("modelo_naranjas.h5")

# 1. CARGAMOS LAS FOTOS DEL EXAMEN FINAL
print("Preparando el examen final...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset", # Recuerda cambiar a "dataset_extendido" si entrenaste con esa carpeta
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(60, 60),
    batch_size=16
    # Al quitar el shuffle, TensorFlow vuelve a su estado normal (revuelve las fotos de forma segura)
)

# 2 y 3. EXAMINAR A LA IA LOTE POR LOTE (El método infalible)
print("La IA está analizando las fotos...")
y_true = []
y_pred = []

# En lugar de separar las respuestas y predecir todo de golpe, lo hacemos al mismo tiempo
for imagenes, respuestas_reales in val_ds:
    # Guardamos las respuestas reales de este grupito de fotos
    y_true.extend(respuestas_reales.numpy())
    
    # Hacemos que la IA adivine este mismo grupito
    prediccion_lote = modelo.predict(imagenes, verbose=0)
    
    # Convertimos los porcentajes a 0s y 1s y los guardamos
    y_pred.extend((prediccion_lote > 0.5).astype(int).flatten())

# 4. CALCULAR LA MATRIZ DE CONFUSIÓN
cm = confusion_matrix(y_true, y_pred)

# 5. DIBUJAR LA MATRIZ
print("¡Examen calificado! Mostrando resultados...")
nombres_clases = ['Buenas (0)', 'Verdes (1)']
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nombres_clases)

disp.plot(cmap=plt.cm.Oranges) 
plt.title("Matriz de Confusión - Detector de Naranjas")
plt.xlabel("Lo que predijo la IA")
plt.ylabel("La realidad (Lo que verdaderamente era)")
plt.show()