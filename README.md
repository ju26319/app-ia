# Detector de placas vehiculares con visión artificial

Aplicación local desarrollada con Streamlit. Combina detección de regiones de placas mediante YOLOv8 y reconocimiento óptico de caracteres mediante Tesseract OCR, ejecutado en el propio equipo. No requiere Anthropic, claves API ni pagos por consulta.

## Flujo de procesamiento

```text
Imagen / cámara / video
        ↓
Detección de la región de placa con YOLOv8
        ↓
Recorte y preprocesamiento de imagen
        ↓
Lectura local del texto con Tesseract OCR
        ↓
Resultado, historial de sesión y recibo PDF
```

## Funcionalidades

- Carga de imágenes JPG, PNG, WEBP y BMP.
- Captura desde cámara del navegador.
- Análisis de videos fotograma a fotograma.
- Detección de placas con el modelo YOLO incluido (`best.pt`).
- OCR local con varias variantes de preprocesamiento.
- Historial de resultados y exportación PDF.

## Tecnologías

Python · Streamlit · Ultralytics YOLOv8 · OpenCV · NumPy · Pillow · Tesseract OCR · pytesseract · ReportLab

## Requisitos

- Python 3.10 o superior compatible con las dependencias.
- Homebrew en macOS para instalar el ejecutable Tesseract.
- Archivo de pesos `best.pt` en la carpeta del proyecto.

## Instalación en macOS

```bash
brew install tesseract
git clone https://github.com/ju26319/app-ia.git
cd app-ia
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

En Windows y Linux también se debe instalar el ejecutable Tesseract mediante el gestor de paquetes correspondiente antes de iniciar Streamlit.

## Evaluación y limitaciones

La calidad del OCR depende de la resolución, iluminación, ángulo, enfoque, reflejos y tamaño de la placa. La confianza reportada por Tesseract es una estimación del motor OCR y no equivale a una probabilidad calibrada de que la matrícula sea correcta. El formato colombiano de tres letras y tres números se utiliza como validación; el sistema no debe considerarse un mecanismo oficial de identificación sin validación adicional.

El procesamiento de imágenes se realiza localmente en esta versión y no se envía a un servicio de visión externo.

## Autoría

Proyecto desarrollado en el contexto de Talento Tech 2026.
