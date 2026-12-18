# Detector de placas vehiculares con visión artificial

Aplicación desarrollada con Streamlit para detectar placas vehiculares en imágenes, fotografías capturadas desde cámara y videos. El flujo combina detección de regiones con YOLOv8 y lectura contextual del texto mediante Claude Vision.

## Flujo de procesamiento

```text
Imagen / cámara / video
        ↓
Detección de la región de placa con YOLOv8
        ↓
Recorte y preprocesamiento de imagen
        ↓
Lectura del texto con Claude Vision
        ↓
Resultado estructurado e historial de sesión
```

## Funcionalidades

- Carga de imágenes JPG/PNG.
- Captura desde cámara del navegador.
- Análisis de archivos de video fotograma a fotograma.
- Detección de la región de placa mediante un modelo YOLO.
- Lectura de texto mediante la API de Anthropic.
- Historial de resultados durante la sesión.

## Tecnologías

Python · Streamlit · Ultralytics YOLOv8 · OpenCV · NumPy · Pillow · Anthropic API

## Requisitos

- Python 3.10 (según la configuración de despliegue del proyecto).
- Dependencias declaradas en `requirements.txt`.
- Archivo de pesos `best.pt` en la ubicación esperada por la aplicación.
- Variable de entorno `ANTHROPIC_API_KEY`.

## Instalación y ejecución

```bash
git clone https://github.com/ju26319/app-ia.git
cd app-ia
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

Configura la clave de Anthropic:

```bash
# macOS/Linux
export ANTHROPIC_API_KEY="tu_clave"

# PowerShell
$env:ANTHROPIC_API_KEY="tu_clave"
```

Ejecuta la aplicación:

```bash
streamlit run app.py
```

## Despliegue

En Streamlit Community Cloud, conecta el repositorio, selecciona `app.py` como archivo principal y configura `ANTHROPIC_API_KEY` en **App settings → Secrets**. Verifica que el archivo de pesos esté disponible en el despliegue y considera el consumo de memoria al procesar videos.

## Evaluación y limitaciones

El rendimiento depende de la calidad de imagen, iluminación, ángulo, oclusión, resolución y características de las placas. Las cifras de precisión obtenidas en pruebas propias deben reportarse junto con el conjunto de evaluación y sus condiciones; no representan una garantía de desempeño en todos los escenarios.

Las imágenes enviadas a Claude Vision se procesan mediante un servicio externo. No utilices imágenes sensibles o datos personales sin contar con autorización y una base legítima para hacerlo.

## Autoría

Proyecto desarrollado en el contexto de Talento Tech 2026.
