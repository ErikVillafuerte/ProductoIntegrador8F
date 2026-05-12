import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import os
import shutil

# 1. EL MOTOR DE TRANSFORMACIONES (Data Augmentation)
# Aquí definimos qué "filtros" se le aplicarán aleatoriamente a las fotos
datagen = ImageDataGenerator(
    rotation_range=40,         # Rota la foto al azar hasta 40 grados
    width_shift_range=0.15,    # Desplaza la naranja horizontalmente
    height_shift_range=0.15,   # Desplaza la naranja verticalmente
    zoom_range=0.2,            # Le hace un poco de zoom in/out
    horizontal_flip=True,      # Aplica el efecto espejo en X 
    vertical_flip=True,        # Aplica el efecto de cabeza en Y
    brightness_range=[0.7, 1.3], # Juega con la iluminación (simula días nublados o muy soleados)
    fill_mode='nearest'        # Rellena los huecos que queden al rotar
)

# --- CAMBIA ESTAS DOS LÍNEAS ---
carpeta_origen = "dataset"
carpeta_destino = "dataset_extendido"
# -------------------------------
clases = ['buenas', 'verdes']

# Crear la carpeta principal de destino si no existe
os.makedirs(carpeta_destino, exist_ok=True)

print("Iniciando la clonación y modificación de imágenes...")

for clase in clases:
    ruta_origen_clase = os.path.join(carpeta_origen, clase)
    ruta_destino_clase = os.path.join(carpeta_destino, clase)
    
    # Crear las subcarpetas 'buenas' y 'verdes' en el destino
    os.makedirs(ruta_destino_clase, exist_ok=True)
    
    print(f"\nProcesando carpeta: {clase}")
    
    contador_originales = 0
    contador_nuevas = 0
    
    # Leer las fotos de la carpeta original
    for nombre_archivo in os.listdir(ruta_origen_clase):
        if nombre_archivo.lower().endswith(('.png', '.jpg', '.jpeg')):
            ruta_img = os.path.join(ruta_origen_clase, nombre_archivo)
            
            # Copiar la foto original intacta al nuevo destino
            shutil.copy(ruta_img, os.path.join(ruta_destino_clase, nombre_archivo))
            contador_originales += 1
            
            # Cargar imagen y convertir a matriz matemática
            img = load_img(ruta_img)
            x = img_to_array(img)
            x = x.reshape((1,) + x.shape) # Agregar dimensión de "lote"
            
            # GENERAR 5 FOTOS NUEVAS POR CADA ORIGINAL
            # (Puedes cambiar el 5 por el número que quieras)
            i = 0
            for batch in datagen.flow(x, batch_size=1, 
                                      save_to_dir=ruta_destino_clase, 
                                      save_prefix='modificada', 
                                      save_format='jpg'):
                i += 1
                contador_nuevas += 1
                if i >= 5: 
                    break # Detiene el ciclo cuando ya generó 5 variaciones de esa foto

    print(f" -> Originales leídas: {contador_originales}")
    print(f" -> Nuevas generadas: {contador_nuevas}")
    print(f" -> Total en la nueva carpeta: {contador_originales + contador_nuevas}")

print("\n¡Proceso finalizado con éxito! Revisa tu nueva carpeta 'dataset_extendido'.")