import os
import cv2
import numpy as np
print("Johan Paulo Aros NC 0016")
# 1. Buscar y cargar la imagen automáticamente (detecta .jpg, .png o .jpeg)
nombre_base = 'medico_e_ingeniero'
img = None

for ext in ['.jpg', '.png', '.jpeg', '.JPG', '.PNG']:
  if os.path.exists(nombre_base + ext):
    img = cv2.imread(nombre_base + ext)
    print(f'Imagen cargada exitosamente: {nombre_base + ext}')
    break

if img is None:
  print(f"Error: No se encontró '{nombre_base}' con extensión .jpg o .png.")
  print('Verifica que la imagen esté dentro de la carpeta del proyecto.')
  exit()

# 2. Conversión a Escala de Grises (Grayscale)
gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 3. Umbralización Adaptativa (Adaptive Thresholding)
umbral_adaptativo = cv2.adaptiveThreshold(
    gris, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
)

# 4. Detección de Bordes Canny (Canny Edge Detection)
bordes = cv2.Canny(img, 100, 200)

# 5. Redimensionar Imagen (Image Resizing) - al 50% de su tamaño original
ancho = int(img.shape[1] * 0.5)
alto = int(img.shape[0] * 0.5)
redimensionada = cv2.resize(img, (ancho, alto), interpolation=cv2.INTER_AREA)

# 6. Desenfoque Gaussiano (Gaussian Blur)
desenfoque = cv2.GaussianBlur(img, (15, 15), 0)

# 7. Máscara de Espacio de Color HSV (Color Space HSV Masking - tonos azules)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
azul_bajo = np.array([90, 50, 50])
azul_alto = np.array([130, 255, 255])
mascara_hsv = cv2.inRange(hsv, azul_bajo, azul_alto)
resultado_hsv = cv2.bitwise_and(img, img, mask=mascara_hsv)

# 8. Detección de Rostros / Contornos (Con respaldo automático por si falla HaarCascades)
img_rostros = img.copy()

if hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data'):
  detector_rostros = cv2.CascadeClassifier(
      cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
  )
  rostros = detector_rostros.detectMultiScale(
      gris, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
  )
  for x, y, w, h in rostros:
    cv2.rectangle(img_rostros, (x, y), (x + w, y + h), (0, 255, 0), 3)
    cv2.putText(
        img_rostros,
        'Rostro',
        (x, y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
else:
  # Respaldo usando detección de contornos principales si tu instalación de cv2 está incompleta
  print('Aviso: Usando detección de contornos como respaldo de CascadeClassifier.')
  contornos, _ = cv2.findContours(
      bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  for cnt in contornos:
    if cv2.contourArea(cnt) > 1500:
      x, y, w, h = cv2.boundingRect(cnt)
      cv2.rectangle(img_rostros, (x, y), (x + w, y + h), (0, 255, 0), 2)

# --- GUARDAR RESULTADOS PRIMERO (Por si tu entorno no abre ventanas) ---
os.makedirs('resultados_opencv', exist_ok=True)
cv2.imwrite('resultados_opencv/2_gris.jpg', gris)
cv2.imwrite('resultados_opencv/3_umbral.jpg', umbral_adaptativo)
cv2.imwrite('resultados_opencv/4_bordes.jpg', bordes)
cv2.imwrite('resultados_opencv/5_redimensionada.jpg', redimensionada)
cv2.imwrite('resultados_opencv/6_desenfoque.jpg', desenfoque)
cv2.imwrite('resultados_opencv/7_hsv.jpg', resultado_hsv)
cv2.imwrite('resultados_opencv/8_deteccion.jpg', img_rostros)
print(
    '¡Todas las imágenes procesadas se guardaron en la carpeta'
    " 'resultados_opencv'!"
)

# --- MOSTRAR RESULTADOS EN VENTANA ---
try:
  cv2.imshow('1. Original', redimensionada)
  cv2.imshow('2. Escala de Grises', cv2.resize(gris, (ancho, alto)))
  cv2.imshow(
      '3. Umbral Adaptativo', cv2.resize(umbral_adaptativo, (ancho, alto))
  )
  cv2.imshow('4. Bordes Canny', cv2.resize(bordes, (ancho, alto)))
  cv2.imshow('6. Desenfoque Gaussiano', cv2.resize(desenfoque, (ancho, alto)))
  cv2.imshow(
      '7. Mascara HSV (Azules)', cv2.resize(resultado_hsv, (ancho, alto))
  )
  cv2.imshow('8. Deteccion', cv2.resize(img_rostros, (ancho, alto)))

  print(
      'Presiona cualquier tecla sobre una ventana de imagen para cerrar todo...'
  )
  cv2.waitKey(0)
  cv2.destroyAllWindows()
except Exception as e:
  print(
      'No se pudieron abrir las ventanas gráficas, pero tus imágenes ya están'
      " guardadas en 'resultados_opencv'."
  )
  print("Johan Paulo Aros NC 0016")