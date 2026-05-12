import cv2
import numpy as np
import tensorflow as tf
import serial
import time

# --- CONFIGURACIÓN SERIAL ---
puerto_esp32 = 'COM9' 
baudios = 115200

try:
    esp = serial.Serial(puerto_esp32, baudios, timeout=1)
    print("Conexión con la Antena ESP32 exitosa.")
except Exception as e:
    print(f"Error de conexión: {e}")
    print("No se detectó la ESP32. El código correrá solo en PC.")
    esp = None

print("Cargando cerebro de la IA...")
modelo = tf.keras.models.load_model("modelo_naranjas.h5")
cap = cv2.VideoCapture(0)

tiempo_ultimo_envio = time.time()

while True:
    exito, frame = cap.read()
    if not exito: break

    # Detección por color HSV 
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bajo_madura = np.array([5, 100, 100])
    alto_madura = np.array([35, 255, 255])
    mascara_madura = cv2.inRange(hsv, bajo_madura, alto_madura)

    bajo_verde = np.array([35, 50, 50])
    alto_verde = np.array([85, 255, 255])
    mascara_verde = cv2.inRange(hsv, bajo_verde, alto_verde)

    mascara_total = cv2.bitwise_or(mascara_madura, mascara_verde)
    contornos, _ = cv2.findContours(mascara_total, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    naranja_detectada = False

    if contornos:
        c = max(contornos, key=cv2.contourArea)
        if cv2.contourArea(c) > 3000:
            naranja_detectada = True
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 200, 0), 2)

            zona = frame[y:y+h, x:x+w]
            if zona.size != 0:
                # Procesar para la IA de tu laptop
                zona_rgb = cv2.cvtColor(zona, cv2.COLOR_BGR2RGB)
                img_res = cv2.resize(zona_rgb, (60, 60))
                img_array = tf.keras.utils.img_to_array(img_res)
                img_array = np.expand_dims(img_array, axis=0)

                # Predicción en la computadora
                prediccion = modelo.predict(img_array, verbose=0)
                resultado = prediccion[0][0]

                # --- ENVIAR EL NÚMERO A LA ESP32 ---
                if esp:
                    mensaje = f"{resultado:.4f}\n"
                    esp.write(mensaje.encode('utf-8'))
                # --- ENVIAR EL NÚMERO A LA ESP32 (Con Semáforo) ---
                if esp and (time.time() - tiempo_ultimo_envio > 0.5):
                    mensaje = f"{resultado:.4f}\n"
                    esp.write(mensaje.encode('utf-8'))
                    tiempo_ultimo_envio = time.time() # Reiniciamos el cronómetro

                # Texto en la ventana de la laptop
                if resultado < 0.5:
                    label, color = f"BUENA ({(1.0-resultado)*100:.1f}%)", (0, 255, 0)
                else:
                    label, color = f"VERDE ({resultado*100:.1f}%)", (0, 0, 255)
                
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if not naranja_detectada:
        cv2.putText(frame, "Buscando naranjas...", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("SmartCitrus - Servidor de Exposicion", frame)
    if cv2.waitKey(1) & 0xFF == ord('x'): break

cap.release()
cv2.destroyAllWindows()
if esp: esp.close()