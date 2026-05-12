import cv2
import serial
import time
import numpy as np

puerto_esp32 = 'COM3' # <--- REVISA QUE SEA TU PUERTO
baudios = 115200

texto_estado = "A Esperando a ESP32..."
color_texto = (0, 255, 255) 
placa_lista_para_foto = False 
tiempo_ultimo_envio = time.time()

print("Conectando a la ESP32...")
try:
    esp = serial.Serial(puerto_esp32, baudios, timeout=0.1)
    print("Conexion exitosa. Esperando INICIO...")
except Exception as e:
    print(f"Error: {e}")
    exit()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    # --- ESCUCHAR A LA PLACA ---
    if esp.in_waiting > 0:
        try:
            linea = esp.readline().decode('utf-8').strip()
            
            if linea:
                if linea == "INICIO":
                    placa_lista_para_foto = True 
                elif linea == "OK":
                    placa_lista_para_foto = True 
                else:
                    # ¡INTERCEPTAMOS EL NÚMERO MATEMÁTICO!
                    try:
                        probabilidad = float(linea)
                        
                        if probabilidad < 0.5:
                            texto_estado = f"BUENA (IA: {probabilidad:.4f})"
                            color_texto = (0, 255, 0)
                        else:
                            texto_estado = f"VERDE (IA: {probabilidad:.4f})"
                            color_texto = (0, 0, 255)
                    except ValueError:
                        pass 

        except Exception as e:
            pass

    # Dibujar cuadro
    alto, ancho, _ = frame.shape
    inicio_x, inicio_y = int(ancho/2) - 100, int(alto/2) - 100
    fin_x, fin_y = int(ancho/2) + 100, int(alto/2) + 100
    cv2.rectangle(frame, (inicio_x, inicio_y), (fin_x, fin_y), (255, 255, 255), 2)

    # --- ENVIAR FOTO ---
    if placa_lista_para_foto:
        zona_naranja = frame[inicio_y:fin_y, inicio_x:fin_x]
        zona_rgb = cv2.cvtColor(zona_naranja, cv2.COLOR_BGR2RGB)
        imagen_redimensionada = cv2.resize(zona_rgb, (60, 60))
        pixeles = imagen_redimensionada.flatten().astype(np.uint8)

        esp.write(pixeles.tobytes())
        
        placa_lista_para_foto = False 
        tiempo_ultimo_envio = time.time() 

    # Seguridad contra atascos
    elif time.time() - tiempo_ultimo_envio > 2.0:
        placa_lista_para_foto = True
        esp.reset_input_buffer()
        tiempo_ultimo_envio = time.time()

    # Pintar texto
    cv2.putText(frame, texto_estado, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_texto, 2)
    cv2.imshow('SmartCitrus - Diagnostico', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
esp.close()