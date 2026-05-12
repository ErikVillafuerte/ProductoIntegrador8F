import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

ANCHO_IMG = 60
ALTO_IMG = 60
TAMANO_LOTE = 16

print("Cargando datos...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    "C:/VillafuerteDeLara_ErikGabriel_P2_P1/Proyecto_Naranjas/dataset",
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(ALTO_IMG, ANCHO_IMG),
    batch_size=TAMANO_LOTE,
    )
val_ds = tf.keras.utils.image_dataset_from_directory(
    "C:/VillafuerteDeLara_ErikGabriel_P2_P1/Proyecto_Naranjas/dataset",
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(ALTO_IMG, ANCHO_IMG),
    batch_size=TAMANO_LOTE,
)

modelo = models.Sequential([
    layers.Rescaling(1.0 / 255, input_shape=(ALTO_IMG, ANCHO_IMG, 3)),

    layers.Conv2D(16, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

print("Compilando modelo...")
modelo.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
historial = modelo.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20
)

modelo.save("modelo_naranjas.h5")
print("\nModelo guardado como modelo_naranjas.h5")

plt.plot(historial.history["accuracy"], label="Precisión de entrenamiento")
plt.plot(historial.history["val_accuracy"], label="Precisión de validación")
plt.xlabel("Época")
plt.ylabel("Precisión")
plt.legend()
plt.show()

