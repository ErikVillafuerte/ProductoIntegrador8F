import cv2
import serial
import time
import numpy as np

# --- CONFIGURACIÓN ---
puerto_esp32 = 'COM9' # <--- VERIFICA TU PUERTO
baudios = 115200

print("Conectando a la placa...")
try:
    esp = serial.Serial(puerto_esp32, baudios, timeout=0.1)
    print("Conectado. Esperando arranque de IA...")
except Exception as e:
    print(f"Error: {e}")
    exit()

cap = cv2.VideoCapture(0)
placa_lista = False
texto_estado = "A Esperando ESP32..."
color_texto = (0, 255, 255)

while True:
    ret, frame = cap.read()
    if not ret: break

    # 1. Escuchar a la placa
    if esp.in_waiting > 0:
        try:
            linea = esp.readline().decode('utf-8').strip()
            if linea == "INICIO" or linea == "OK":
                placa_lista = True
            elif linea == "B":
                texto_estado = "BUENA"
                color_texto = (0, 255, 0)
            elif linea == "V":
                texto_estado = "VERDE"
                color_texto = (0, 0, 255)
        except:
            pass

    # 2. Dibujar cuadro de escaneo
    alto, ancho, _ = frame.shape
    inicio_x, inicio_y = int(ancho/2) - 100, int(alto/2) - 100
    fin_x, fin_y = int(ancho/2) + 100, int(alto/2) + 100
    cv2.rectangle(frame, (inicio_x, inicio_y), (fin_x, fin_y), (255, 255, 255), 2)

    # 3. Enviar foto solo si la placa está lista
    if placa_lista:
        zona = frame[inicio_y:fin_y, inicio_x:fin_x]
        zona_rgb = cv2.cvtColor(zona, cv2.COLOR_BGR2RGB) # Cura de color
        img_60 = cv2.resize(zona_rgb, (60, 60))
        
        # Mandar los bytes puros
        esp.write(img_60.flatten().astype(np.uint8).tobytes())
        placa_lista = False # Esperamos hasta el próximo "OK"

    # Mostrar interfaz
    cv2.putText(frame, texto_estado, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color_texto, 2)
    cv2.imshow('SmartCitrus - Edge AI Puro', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
esp.close()