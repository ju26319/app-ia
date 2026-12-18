# Detector de placas vehiculares

Aplicación de análisis de **fotografías** con Streamlit. YOLOv8 detecta las regiones de las placas y el usuario puede elegir entre dos motores OCR:

- **Claude Vision:** modo avanzado, pensado para priorizar la precisión visual. Requiere una API key de Anthropic y puede generar cargos según el uso.
- **Tesseract OCR local:** alternativa gratuita que procesa la imagen en el propio equipo, sin enviar imágenes a servicios externos.

## Flujo

```text
Fotografía del vehículo
        ↓
Detección de placa con YOLOv8
        ↓
Recorte de la región detectada
        ↓
Elección del OCR: Claude Vision o Tesseract local
        ↓
Matrícula, confianza disponible, recortes e informe PDF
```

## Funciones

- Carga de fotografías JPG, JPEG, PNG, WEBP y BMP.
- Detección de placas con el modelo YOLO incluido (`best.pt`).
- Selección entre Claude Vision y Tesseract OCR local.
- Historial de detecciones de la sesión.
- Recortes de placas y descarga de recibos e historial en PDF.

La interfaz se limita intencionalmente al análisis de imágenes fijas; no incluye captura de cámara ni procesamiento de video.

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

## Uso

1. Sube una fotografía del vehículo.
2. Ajusta el umbral mínimo de confianza de YOLO si es necesario.
3. En el panel lateral selecciona el motor OCR.
4. Para Claude Vision, introduce tu clave de Anthropic en el campo protegido. No la publiques en GitHub ni la compartas en capturas.
5. Para uso sin API, selecciona Tesseract local.

## Consideraciones

La precisión depende de la calidad, iluminación, resolución y ángulo de la fotografía. La confianza informada por un motor OCR no equivale necesariamente a una probabilidad calibrada. Verifica siempre la matrícula antes de utilizar el resultado para decisiones operativas.

Claude Vision envía el recorte de la placa al servicio de Anthropic para su análisis. Tesseract procesa localmente. El modo Claude requiere una API key y está sujeto a los precios y condiciones del proveedor.

## Tecnologías

Python · Streamlit · Ultralytics YOLOv8 · OpenCV · Pillow · Tesseract OCR · pytesseract · Anthropic API · ReportLab

## Autoría

Proyecto desarrollado en el contexto de Talento Tech 2026.
