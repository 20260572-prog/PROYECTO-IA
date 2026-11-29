import io
import os
import pickle
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ==========================================
# CONFIGURACIÓN GENERAL
# ==========================================
st.set_page_config(
    page_title="Clasificador de Papas Nativas",
    page_icon="🥔",
    layout="wide",
)

ARCHIVO_BASE = "base_conocimiento.pkl"
ZIP_LOCAL_DEFECTO = "papas_nativas.zip"
EXTENSIONES_VALIDAS = (".jpg", ".jpeg", ".png", ".webp")
DIM_VECTOR = 352


# ==========================================
# PROCESAMIENTO DE IMÁGENES Y CARACTERÍSTICAS
# ==========================================
def extraer_caracteristicas_imagen(img: Image.Image) -> np.ndarray:
    """Convierte a RGB, redimensiona a 128x128 y extrae un vector compacto de color y forma."""
    img_rgb = img.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS)
    arr_rgb = np.asarray(img_rgb, dtype=np.float32)

    # 1. Histograma RGB global (48 características)
    hist_rgb = []
    for canal in range(3):
        h, _ = np.histogram(arr_rgb[:, :, canal], bins=16, range=(0, 256))
        hist_rgb.append(h.astype(np.float32))
    hist_rgb = np.concatenate(hist_rgb)
    hist_rgb /= hist_rgb.sum() + 1e-6

    # 2. Histograma HSV global (56 características)
    img_hsv = img_rgb.convert("HSV")
    arr_hsv = np.asarray(img_hsv, dtype=np.float32)
    h_h, _ = np.histogram(arr_hsv[:, :, 0], bins=24, range=(0, 256))
    h_s, _ = np.histogram(arr_hsv[:, :, 1], bins=16, range=(0, 256))
    h_v, _ = np.histogram(arr_hsv[:, :, 2], bins=16, range=(0, 256))
    hist_hsv = np.concatenate([h_h, h_s, h_v]).astype(np.float32)
    hist_hsv /= hist_hsv.sum() + 1e-6

    # 3. Histograma HSV del recorte central (enfoque en el tubérculo, menos fondo: 56 características)
    centro = arr_hsv[32:96, 32:96, :]
    ch_h, _ = np.histogram(centro[:, :, 0], bins=24, range=(0, 256))
    ch_s, _ = np.histogram(centro[:, :, 1], bins=16, range=(0, 256))
    ch_v, _ = np.histogram(centro[:, :, 2], bins=16, range=(0, 256))
    hist_centro = np.concatenate([ch_h, ch_s, ch_v]).astype(np.float32)
    hist_centro = (hist_centro / (hist_centro.sum() + 1e-6)) * 1.5

    # 4. Cuadrícula espacial 8x8 RGB (forma y distribución cromática: 192 características)
    mini = img_rgb.resize((8, 8), Image.Resampling.BILINEAR)
    espacial = (np.asarray(mini, dtype=np.float32).flatten() / 255.0) * 0.5

    vector = np.concatenate([hist_rgb, hist_hsv, hist_centro, espacial]).astype(np.float32)
    norma = np.linalg.norm(vector)
    if norma > 0:
        vector /= norma
    return vector


@st.cache_data(show_spinner=False)
def extraer_caracteristicas_bytes(datos_imagen: bytes) -> np.ndarray:
    """Cachea la extracción de características para acelerar las interacciones por lote."""
    img = Image.open(io.BytesIO(datos_imagen))
    return extraer_caracteristicas_imagen(img)


# ==========================================
# GESTIÓN DE LA BASE DE CONOCIMIENTO
# ==========================================
def crear_base_vacia() -> dict:
    return {
        "vectores": np.empty((0, DIM_VECTOR), dtype=np.float32),
        "etiquetas": [],
        "correcciones": 0,
        "calificaciones": [],
    }


def cargar_base() -> dict:
    if os.path.exists(ARCHIVO_BASE):
        try:
            with open(ARCHIVO_BASE, "rb") as f:
                base = pickle.load(f)
            # Compatibilidad si faltan claves nuevas
            base.setdefault("vectores", np.empty((0, DIM_VECTOR), dtype=np.float32))
            base.setdefault("etiquetas", [])
            base.setdefault("correcciones", 0)
            base.setdefault("calificaciones", [])
            return base
        except Exception:
            return crear_base_vacia()
    return crear_base_vacia()


def guardar_base(base: dict) -> None:
    with open(ARCHIVO_BASE, "wb") as f:
        pickle.dump(base, f)


def agregar_muestra(base: dict, vector: np.ndarray, etiqueta: str, es_correccion: bool = False, archivo: str = "") -> None:
    etiqueta_limpia = etiqueta.strip()
    if not etiqueta_limpia:
        return
    base["vectores"] = np.vstack([base["vectores"], vector.reshape(1, -1).astype(np.float32)])
    base["etiquetas"].append(etiqueta_limpia)
    if es_correccion:
        base["correcciones"] += 1
        base["calificaciones"].append(
            {
                "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "archivo": archivo,
                "variedad_asignada": etiqueta_limpia,
            }
        )
    guardar_base(base)


def cargar_desde_zip(fuente_zip, base: dict, reemplazar: bool = False) -> tuple[int, int]:
    """Lee un archivo ZIP donde cada subcarpeta representa una variedad de papa."""
    if reemplazar:
        base["vectores"] = np.empty((0, DIM_VECTOR), dtype=np.float32)
        base["etiquetas"] = []

    nuevos_vectores = []
    nuevas_etiquetas = []
    errores = 0

    with zipfile.ZipFile(fuente_zip, "r") as zf:
        archivos_img = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and "__MACOSX" not in info.filename
            and not os.path.basename(info.filename).startswith(".")
            and info.filename.lower().endswith(EXTENSIONES_VALIDAS)
        ]

        total = len(archivos_img)
        if total == 0:
            return 0, 0

        barra = st.progress(0, text="Indexando imágenes del ZIP...")
        for i, info in enumerate(archivos_img):
            partes = [p for p in info.filename.split("/") if p]
            variedad = partes[-2] if len(partes) >= 2 else "Sin_variedad"
            try:
                with zf.open(info) as f:
                    img = Image.open(f)
                    vec = extraer_caracteristicas_imagen(img)
                nuevos_vectores.append(vec)
                nuevas_etiquetas.append(variedad)
            except Exception:
                errores += 1

            if (i + 1) % 25 == 0 or (i + 1) == total:
                barra.progress((i + 1) / total, text=f"Procesadas {i + 1} de {total} imágenes...")
        barra.empty()

    if nuevos_vectores:
        matriz_nueva = np.vstack(nuevos_vectores).astype(np.float32)
        if base["vectores"].shape[0] == 0:
            base["vectores"] = matriz_nueva
        else:
            base["vectores"] = np.vstack([base["vectores"], matriz_nueva])
        base["etiquetas"].extend(nuevas_etiquetas)
        guardar_base(base)

    return len(nuevos_vectores), errores


# ==========================================
# CLASIFICACIÓN TOP-3
# ==========================================
def predecir_top3(vector: np.ndarray, base: dict, k: int = 15) -> list[tuple[str, float]]:
    """Devuelve las 3 variedades más probables con su porcentaje de confianza (0-100%)."""
    vectores = base["vectores"]
    etiquetas = base["etiquetas"]

    if vectores.shape[0] == 0:
        return []

    similitudes = vectores @ vector
    k_real = min(k, len(similitudes))

    if k_real < len(similitudes):
        idx_top = np.argpartition(similitudes, -k_real)[-k_real:]
    else:
        idx_top = np.arange(len(similitudes))

    sim_max = float(np.max(similitudes[idx_top]))
    pesos_por_clase: dict[str, float] = {}

    for idx in idx_top:
        sim = max(float(similitudes[idx]), 0.0)
        peso = sim**8
        clase = etiquetas[idx]
        pesos_por_clase[clase] = pesos_por_clase.get(clase, 0.0) + peso

    total_pesos = sum(pesos_por_clase.values())
    if total_pesos <= 0:
        return []

    # Atenúa la confianza si la imagen no se parece visualmente a ninguna muestra conocida
    factor_similitud = min(1.0, max(0.0, (sim_max - 0.55) / 0.30))

    resultados = [
        (clase, round((peso / total_pesos) * 100.0 * factor_similitud, 1))
        for clase, peso in pesos_por_clase.items()
    ]
    resultados.sort(key=lambda x: x[1], reverse=True)
    return resultados[:3]


# ==========================================
# INICIALIZACIÓN DE ESTADO
# ==========================================
if "base" not in st.session_state:
    st.session_state["base"] = cargar_base()

if "calificadas_sesion" not in st.session_state:
    st.session_state["calificadas_sesion"] = {}

base = st.session_state["base"]
variedades_unicas = sorted(set(base["etiquetas"]))


# ==========================================
# BARRA LATERAL (CONFIGURACIÓN Y CARGA ZIP)
# ==========================================
with st.sidebar:
    st.header("⚙️ Configuración")

    exigencia = st.slider(
        "Porcentaje de
