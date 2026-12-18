import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import io
import os
import tempfile
import time
import re
from datetime import datetime
import pytesseract

st.set_page_config(
    page_title="Detector de Placas - Talento Tech 2026",
    page_icon="🚗",
    layout="wide",
)

css_parts = [
    "<style>",
    ".stApp{background:rgb(10,10,15);color:rgb(232,230,240);}",
    "section[data-testid='stSidebar']{background:rgb(8,8,14);}",
    ".hero{background:rgb(13,26,58);border:1px solid rgb(42,26,74);border-radius:16px;padding:2rem;margin-bottom:2rem;}",
    ".hero h1{font-size:2rem;font-weight:800;color:rgb(167,139,250);margin:0;}",
    ".hero p{color:rgb(148,163,184);margin:0;}",
    ".plate-box{background:rgb(15,23,42);border:2px solid rgb(124,58,237);border-radius:12px;padding:1rem;text-align:center;margin-bottom:1rem;}",
    ".plate-text{font-size:2rem;font-weight:700;letter-spacing:2px;color:rgb(241,245,249);background:rgb(30,41,59);border:1px solid rgb(51,65,85);border-radius:8px;padding:8px 20px;display:inline-block;margin:8px 0;font-family:monospace;}",
    ".badge-ok{display:inline-block;background:rgb(6,78,59);color:rgb(52,211,153);font-size:13px;padding:3px 12px;border-radius:99px;}",
    ".badge-low{display:inline-block;background:rgb(69,26,3);color:rgb(251,146,60);font-size:13px;padding:3px 12px;border-radius:99px;}",
    ".metrics{display:flex;gap:12px;margin:12px 0;flex-wrap:wrap;}",
    ".met{flex:1;min-width:100px;background:rgb(15,15,26);border:1px solid rgb(30,32,53);border-radius:10px;padding:12px;text-align:center;}",
    ".met-val{font-size:22px;font-weight:700;color:rgb(167,139,250);font-family:monospace;}",
    ".met-lbl{font-size:11px;color:rgb(100,116,139);}",
    ".hist-item{background:rgb(13,13,24);border:1px solid rgb(26,26,46);border-radius:6px;padding:8px;margin-bottom:6px;font-family:monospace;font-size:13px;display:flex;justify-content:space-between;}",
    ".hist-plate{color:rgb(226,232,240);}",
    ".hist-conf{color:rgb(100,116,139);}",
    ".footer{text-align:center;color:rgb(51,65,85);font-size:12px;margin-top:3rem;padding-top:1rem;border-top:1px solid rgb(26,26,46);}",
    "</style>",
]
st.markdown("".join(css_parts), unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "recibo_counter" not in st.session_state:
    st.session_state.recibo_counter = 1

@st.cache_resource
def load_yolo():
    return YOLO("best.pt")

def detect_plates(model, img_np, conf_thr=0.35):
    results = model(img_np, conf=conf_thr, verbose=False)
    plates = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            pad = 6
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(img_np.shape[1], x2 + pad)
            y2 = min(img_np.shape[0], y2 + pad)
            crop = img_np[y1:y2, x1:x2]
            crop_pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            plates.append((crop_pil, (x1, y1, x2, y2), float(box.conf[0])))
    return sorted(plates, key=lambda x: -x[2])

def upscale(img, min_w=480):
    from PIL import ImageEnhance
    w, h = img.size
    if w < min_w:
        s = min_w / w
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = ImageEnhance.Sharpness(img).enhance(2.0)
    return img

def fix_plate(plate):
    if not plate or plate in ("ILEGIBLE", "ERROR", "ERROR_JSON", "SIN_MODELO"):
        return plate
    plate = plate.upper().strip().replace(" ", "").replace("-", "")
    if len(plate) != 6:
        return plate
    digit_to_letter = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
    letter_to_digit = {"O": "0", "I": "1", "Z": "2", "S": "5", "G": "6", "B": "8", "Q": "0"}
    result = list(plate)
    for i in range(3):
        if result[i].isdigit():
            result[i] = digit_to_letter.get(result[i], result[i])
    for i in range(3, 6):
        if result[i].isalpha():
            result[i] = letter_to_digit.get(result[i], result[i])
    return "".join(result)

def ocr_local(plate_img):
    """OCR local gratuito con Tesseract y varias configuraciones."""
    img = upscale(plate_img, min_w=900)
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    # Ampliar el recorte para que los caracteres ocupen más píxeles.
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 7, 50, 50)
    variants = [
        gray,
        cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY, 31, 9),
    ]
    configs = [
        "--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "--oem 3 --psm 13 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    ]
    candidates = []
    for variant in variants:
        for config in configs:
            try:
                data = pytesseract.image_to_data(
                    variant, config=config, output_type=pytesseract.Output.DICT
                )
                raw = re.sub(r"[^A-Z0-9]", "", "".join(data["text"]).upper())
                confs = []
                for value in data["conf"]:
                    try:
                        number = float(value)
                        if number >= 0:
                            confs.append(number)
                    except (TypeError, ValueError):
                        pass
                confidence = sum(confs) / len(confs) / 100 if confs else 0.0
                plate = fix_plate(raw)
                if re.fullmatch(r"[A-Z]{3}[0-9]{3}", plate or ""):
                    candidates.append((plate, confidence))
            except Exception:
                continue
    if not candidates:
        return "ILEGIBLE", 0.0, "Tesseract OCR local"
    # La confianza procede del motor; no se inventa si Tesseract no la reporta.
    return max(candidates, key=lambda item: item[1])[0], max(
        candidates, key=lambda item: item[1]
    )[1], "Tesseract OCR local"

def draw_boxes(img_np, detections, texts):
    out = img_np.copy()
    for (_, (x1, y1, x2, y2), _), (text, lconf, _) in zip(detections, texts):
        color = (124, 58, 237)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        label = text + "  " + str(round(lconf * 100)) + "%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
        cv2.rectangle(out, (x1, y1 - th - 14), (x1 + tw + 12, y1), color, -1)
        cv2.putText(out, label, (x1 + 6, y1 - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
    return out

# ── PDF generators ─────────────────────────────────────────────────────────────
def generar_recibo_pdf(plate, yolo_conf, ocr_conf, img_pil, numero_recibo):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    now = datetime.now()

    # Fondo blanco
    c.setFillColor(colors.white)
    c.rect(0, 0, w, h, fill=1, stroke=0)

    # Header negro
    c.setFillColor(colors.black)
    c.rect(0, h - 80, w, 80, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 40, "SISTEMA DE DETECCION VEHICULAR")
    c.setFont("Helvetica", 11)
    c.drawCentredString(w / 2, h - 62, "Registro Automatico de Placas")

    # Banda azul recibo
    c.setFillColor(colors.HexColor("#2196F3"))
    c.rect(0, h - 110, w, 30, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 12)
    c.drawCentredString(w / 2, h - 101, "RECIBO N " + str(numero_recibo).zfill(6))

    # Datos
    y = h - 160
    datos = [
        ("FECHA DE DETECCION:", now.strftime("%d/%m/%Y")),
        ("HORA DE DETECCION:", now.strftime("%H:%M:%S")),
        ("CONFIANZA DETECCION YOLO:", str(round(yolo_conf * 100, 2)) + "%"),
        ("CONFIANZA OCR LOCAL:", str(round(ocr_conf * 100, 2)) + "%"),
    ]
    c.setFont("Helvetica-Bold", 10)
    c.setFillColor(colors.black)
    for label, valor in datos:
        c.drawString(3 * cm, y, label)
        c.setFont("Helvetica", 10)
        c.drawString(10 * cm, y, valor)
        c.setFont("Helvetica-Bold", 10)
        y -= 22

    # Caja placa amarilla
    y -= 20
    c.setFillColor(colors.HexColor("#FFD600"))
    c.rect(3 * cm, y - 60, w - 6 * cm, 75, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#333333"))
    c.setFont("Helvetica", 9)
    c.drawCentredString(w / 2, y + 8, "PLACA DETECTADA")
    c.setFont("Helvetica-Bold", 36)
    c.drawCentredString(w / 2, y - 38, plate)

    # Imagen del vehiculo
    y -= 100
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 10)
    c.drawCentredString(w / 2, y, "FOTOGRAFIA DEL VEHICULO")
    y -= 10

    # Convertir imagen PIL a bytes para reportlab
    img_buf = io.BytesIO()
    img_pil_rgb = img_pil.convert("RGB")
    # Redimensionar para que quepa
    max_w, max_h = 400, 300
    img_pil_rgb.thumbnail((max_w, max_h), Image.LANCZOS)
    img_pil_rgb.save(img_buf, format="JPEG", quality=85)
    img_buf.seek(0)

    tmp_img = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmp_img.write(img_buf.read())
    tmp_img.close()

    img_w, img_h = img_pil_rgb.size
    x_img = (w - img_w) / 2
    c.drawImage(tmp_img.name, x_img, y - img_h, width=img_w, height=img_h)
    os.unlink(tmp_img.name)

    # Footer
    c.setFillColor(colors.HexColor("#888888"))
    c.setFont("Helvetica", 8)
    c.drawCentredString(w / 2, 30, "Este documento es generado automaticamente por el Sistema de Deteccion Vehicular")

    c.save()
    buf.seek(0)
    return buf

def generar_historial_pdf(history):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4
    now = datetime.now()

    # Header
    c.setFillColor(colors.black)
    c.rect(0, h - 80, w, 80, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawCentredString(w / 2, h - 40, "HISTORIAL DE DETECCIONES")
    c.setFont("Helvetica", 11)
    c.drawCentredString(w / 2, h - 62, "Sistema de Deteccion Vehicular - Talento Tech 2026")

    # Banda azul
    c.setFillColor(colors.HexColor("#2196F3"))
    c.rect(0, h - 110, w, 30, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 11)
    c.drawCentredString(w / 2, h - 101, "Generado: " + now.strftime("%d/%m/%Y %H:%M:%S"))

    # Tabla encabezado
    y = h - 145
    c.setFillColor(colors.HexColor("#333333"))
    c.rect(2 * cm, y - 5, w - 4 * cm, 25, fill=1, stroke=0)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(3 * cm, y + 5, "N")
    c.drawString(5 * cm, y + 5, "PLACA")
    c.drawString(12 * cm, y + 5, "CONFIANZA")
    c.drawString(16 * cm, y + 5, "ESTADO")

    y -= 30
    for i, entry in enumerate(reversed(history)):
        if y < 60:
            c.showPage()
            y = h - 60

        bg = colors.HexColor("#F5F5F5") if i % 2 == 0 else colors.white
        c.setFillColor(bg)
        c.rect(2 * cm, y - 5, w - 4 * cm, 22, fill=1, stroke=0)

        conf_pct = round(entry["conf"] * 100, 1)
        estado = "ALTA" if entry["conf"] >= 0.85 else "BAJA"
        estado_color = colors.HexColor("#2E7D32") if entry["conf"] >= 0.85 else colors.HexColor("#E65100")

        c.setFillColor(colors.black)
        c.setFont("Helvetica", 10)
        c.drawString(3 * cm, y + 5, str(len(history) - i))
        c.setFont("Helvetica-Bold", 11)
        c.drawString(5 * cm, y + 5, entry["plate"])
        c.setFont("Helvetica", 10)
        c.drawString(12 * cm, y + 5, str(conf_pct) + "%")
        c.setFillColor(estado_color)
        c.setFont("Helvetica-Bold", 10)
        c.drawString(16 * cm, y + 5, estado)

        y -= 25

    # Resumen
    y -= 20
    total = len(history)
    altas = sum(1 for e in history if e["conf"] >= 0.85)
    c.setFillColor(colors.HexColor("#E3F2FD"))
    c.rect(2 * cm, y - 10, w - 4 * cm, 55, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(3 * cm, y + 30, "RESUMEN")
    c.setFont("Helvetica", 10)
    c.drawString(3 * cm, y + 12, "Total de detecciones: " + str(total))
    c.drawString(3 * cm, y - 2, "Detecciones con alta confianza (>85%): " + str(altas) + " de " + str(total))

    # Footer
    c.setFillColor(colors.HexColor("#888888"))
    c.setFont("Helvetica", 8)
    c.drawCentredString(w / 2, 30, "Este documento es generado automaticamente por el Sistema de Deteccion Vehicular")

    c.save()
    buf.seek(0)
    return buf

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuracion")
    conf_threshold = st.slider("Confianza YOLO minima", 0.1, 0.9, 0.35, 0.05)
    show_crops = st.checkbox("Mostrar recortes", value=True)
    st.markdown("---")
    st.markdown("**Historial**")
    if st.session_state.history:
        for e in reversed(st.session_state.history[-10:]):
            pct = str(round(e["conf"] * 100))
            st.markdown(
                '<div class="hist-item"><span class="hist-plate">' + e["plate"] +
                '</span><span class="hist-conf">' + pct + '%</span></div>',
                unsafe_allow_html=True,
            )
        if st.button("Limpiar"):
            st.session_state.history = []
            st.rerun()
        st.markdown("---")
        pdf_hist = generar_historial_pdf(st.session_state.history)
        st.download_button(
            label="Descargar Historial PDF",
            data=pdf_hist,
            file_name="historial_placas_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".pdf",
            mime="application/pdf",
        )
    else:
        st.caption("Sin placas aun")

# ── Hero ─────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="hero"><h1>Detector de Placas</h1>'
    '<p>YOLOv8 + Tesseract OCR local - Sin API ni costos por consulta</p></div>',
    unsafe_allow_html=True,
)

with st.spinner("Cargando modelo YOLO..."):
    yolo_model = load_yolo()

try:
    pytesseract.get_tesseract_version()
    st.success("OCR local disponible: Tesseract.", icon="✅")
except Exception:
    st.error("No se encuentra Tesseract instalado. Instálalo con: brew install tesseract")

tab_img, tab_cam, tab_video = st.tabs(["Imagen", "Camara", "Video"])

def process_image(img_pil):
    img_np = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    with st.spinner("Detectando placas con YOLO..."):
        t0 = time.time()
        detections = detect_plates(yolo_model, img_np, conf_thr=conf_threshold)
        yolo_ms = int((time.time() - t0) * 1000)
    if not detections:
        st.error("No se detectaron placas. Baja la confianza minima o usa otra foto.")
        return
    texts = []
    ocr_ms = 0
    model_used = "Tesseract OCR local"
    with st.spinner("Leyendo caracteres con Tesseract OCR local..."):
        t1 = time.time()
        for crop_pil, _, _ in detections:
            text, lconf, model_used = ocr_local(crop_pil)
            texts.append((text, lconf, model_used))
            if text != "ILEGIBLE":
                st.session_state.history.append({"plate": text, "conf": lconf})
        ocr_ms = int((time.time() - t1) * 1000)

    annotated = draw_boxes(img_np, detections, texts)
    annotated_pil = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

    col_img, col_res = st.columns([1.3, 1])
    with col_img:
        st.image(annotated_pil, use_column_width=True, caption="Resultado")
    with col_res:
        avg = int(np.mean([c for _, c, _ in texts]) * 100) if texts else 0
        st.markdown(
            '<div class="metrics">'
            '<div class="met"><div class="met-val">' + str(len(detections)) + '</div><div class="met-lbl">Placas</div></div>'
            '<div class="met"><div class="met-val">' + str(avg) + '%</div><div class="met-lbl">Confianza</div></div>'
            '<div class="met"><div class="met-val">' + str(yolo_ms) + 'ms</div><div class="met-lbl">YOLO</div></div>'
            '<div class="met"><div class="met-val">' + str(ocr_ms) + 'ms</div><div class="met-lbl">OCR local</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        st.caption("Modelo: " + model_used)

        for i, ((crop_pil, _, yconf), (text, lconf, _)) in enumerate(zip(detections, texts)):
            badge = "badge-ok" if lconf >= 0.85 else "badge-low"
            st.markdown(
                '<div class="plate-box">'
                '<div style="color:rgb(148,163,184);font-size:12px;margin-bottom:6px">PLACA ' + str(i + 1) + '</div>'
                '<div class="plate-text">' + text + '</div><br>'
                '<span class="' + badge + '">OCR local ' + str(round(lconf * 100, 1)) + '%  YOLO ' + str(round(yconf * 100, 1)) + '%</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            if show_crops:
                st.image(crop_pil, caption="Recorte " + str(i + 1), width=240)

            # Boton descargar recibo PDF
            if text not in ("OCR desactivado", "ILEGIBLE", "ERROR", "SIN_MODELO", "ERROR_JSON"):
                num = st.session_state.recibo_counter
                pdf_buf = generar_recibo_pdf(text, yconf, lconf, img_pil, num)
                st.download_button(
                    label="Descargar Recibo PDF - " + text,
                    data=pdf_buf,
                    file_name="recibo_" + text + "_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".pdf",
                    mime="application/pdf",
                    key="recibo_" + str(i) + "_" + str(time.time()),
                )
                st.session_state.recibo_counter += 1

with tab_img:
    uploaded = st.file_uploader(
        "Sube una imagen del vehiculo",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        label_visibility="collapsed",
    )
    if uploaded:
        process_image(Image.open(uploaded).convert("RGB"))

with tab_cam:
    cam = st.camera_input("Toma una foto")
    if cam:
        process_image(Image.open(cam).convert("RGB"))

with tab_video:
    vfile = st.file_uploader(
        "Sube un video",
        type=["mp4", "avi", "mov", "mkv"],
        label_visibility="collapsed",
        key="vid",
    )
    fstep = st.slider("Analizar cada N fotogramas", 10, 60, 30)
    if vfile and st.button("Analizar video"):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp.write(vfile.read())
            tmp_path = tmp.name
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        found = {}
        prog = st.progress(0, text="Analizando...")
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if idx % fstep == 0:
                dets = detect_plates(yolo_model, frame, conf_thr=conf_threshold)
                if dets:
                    for crop_pil, _, _ in dets:
                        text, lconf, _ = ocr_local(crop_pil)
                        if text not in ("ILEGIBLE", "ERROR", "SIN_MODELO", "ERROR_JSON") and lconf > 0.6:
                            found[text] = max(found.get(text, 0), lconf)
                            st.session_state.history.append({"plate": text, "conf": lconf})
            idx += 1
            prog.progress(min(idx / max(total, 1), 1.0), text="Fotograma " + str(idx) + "/" + str(total))
        cap.release()
        os.unlink(tmp_path)
        prog.empty()
        if found:
            st.success(str(len(found)) + " placa(s) encontradas")
            for plate, conf in sorted(found.items(), key=lambda x: -x[1]):
                badge = "badge-ok" if conf >= 0.85 else "badge-low"
                st.markdown(
                    '<div class="plate-box"><div class="plate-text">' + plate + '</div><br>'
                    '<span class="' + badge + '">Confianza: ' + str(round(conf * 100, 1)) + '%</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.warning("No se detectaron placas legibles en el video.")

st.markdown(
    '<div class="footer">Talento Tech - Bootcamp IA Innovador 2026 - YOLOv8 + Tesseract OCR local</div>',
    unsafe_allow_html=True,
)
