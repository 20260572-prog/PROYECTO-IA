import io
import os
import pickle
import tempfile
import uuid
import zipfile
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from torchvision import models, transforms

st.set_page_config(
    page_title="Clasificador de Papas Nativas",
    layout="wide",
)

DATA_DIR = Path("datos_papas")
IMG_DIR = DATA_DIR / "imagenes"
KB_PATH = DATA_DIR / "base_conocimiento.pkl"
MODEL_PATH = DATA_DIR / "clasificador.joblib"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DATA_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource
def cargar_extractor():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.EfficientNet_B0_Weights.DEFAULT
    modelo = models.efficientnet_b0(weights=weights)
    modelo.classifier = nn.Identity()
    modelo.eval()
    modelo.to(device)
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return modelo, transform, device


def cargar_base():
    if KB_PATH.exists():
        with open(KB_PATH, "rb") as f:
            kb = pickle.load(f)
        embs = kb.get("embeddings", [])
        if len(embs) > 0:
            kb["embeddings"] = np.asarray(embs, dtype=np.float32)
        else:
            kb["embeddings"] = np.empty((0, 1280), dtype=np.float32)
        kb["labels"] = list(kb.get("labels", []))
        kb["correcciones"] = int(kb.get("correcciones", 0))
        return kb
    return {
        "embeddings": np.empty((0, 1280), dtype=np.float32),
        "labels": [],
        "correcciones": 0,
    }


def guardar_base(kb):
    with open(KB_PATH, "wb") as f:
        pickle.dump(kb, f)


def cargar_clasificador():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def entrenar_y_guardar(kb):
    variedades = set(kb["labels"])
    if len(variedades) < 2:
        guardar_base(kb)
        return None
    clf = LogisticRegression(max_iter=1000)
    clf.fit(kb["embeddings"], kb["labels"])
    joblib.dump(clf, MODEL_PATH)
    guardar_base(kb)
    return clf


def extraer_embedding_imagen(imagen_pil, extractor, transform, device):
    tensor = transform(imagen_pil.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = extractor(tensor).cpu().numpy().flatten().astype(np.float32)
    return emb


def recolectar_imagenes_por_variedad(ruta_raiz: Path, limite_por_variedad: int = 0):
    pares = []
    for actual, _, archivos in os.walk(ruta_raiz):
        ruta_actual = Path(actual)
        if "__MACOSX" in ruta_actual.parts or ruta_actual.name.startswith("."):
            continue
        imgs = [
            ruta_actual / a
            for a in sorted(archivos)
            if not a.startswith(".") and Path(a).suffix.lower() in IMAGE_EXTS
        ]
        if not imgs:
            continue
        variedad = ruta_actual.name
        if limite_por_variedad > 0:
            imgs = imgs[:limite_por_variedad]
        for img_path in imgs:
            pares.append((img_path, variedad))
    return pares


def importar_desde_directorio(ruta_raiz: Path, limite_por_variedad: int, kb, extractor, transform, device):
    pares = recolectar_imagenes_por_variedad(ruta_raiz, limite_por_variedad)
    if not pares:
        st.error("No se encontraron carpetas con imágenes válidas (.jpg, .png, .webp).")
        return kb, cargar_clasificador()

    total = len(pares)
    barra = st.progress(0, text=f"Procesando 0 / {total} imágenes...")
    nuevos_embs = []
    nuevas_etiquetas = []
    batch_size = 32

    for inicio in range(0, total, batch_size):
        lote = pares[inicio : inicio + batch_size]
        tensores = []
        etiquetas_lote = []
        for ruta_img, variedad in lote:
            try:
                with Image.open(ruta_img) as im:
                    tensores.append(transform(im.convert("RGB")))
                    etiquetas_lote.append(variedad)
            except Exception:
                continue

        if tensores:
            batch_tensor = torch.stack(tensores).to(device)
            with torch.no_grad():
                embs_lote = extractor(batch_tensor).cpu().numpy().astype(np.float32)
            nuevos_embs.append(embs_lote)
            nuevas_etiquetas.extend(etiquetas_lote)

        procesadas = min(inicio + batch_size, total)
        barra.progress(procesadas / total, text=f"Procesando {procesadas} / {total} imágenes...")

    barra.empty()

    if not nuevos_embs:
        st.error("No se pudo leer ninguna imagen válida.")
        return kb, cargar_clasificador()

    matriz_nueva = np.vstack(nuevos_embs)
    if len(kb["embeddings"]) > 0:
        kb["embeddings"] = np.vstack([kb["embeddings"], matriz_nueva])
    else:
        kb["embeddings"] = matriz_nueva
    kb["labels"].extend(nuevas_etiquetas)

    clf = entrenar_y_guardar(kb)
    st.success(
        f"Importadas {len(nuevas_etiquetas)} imágenes de {len(set(nuevas_etiquetas))} variedades."
    )
    return kb, clf


extractor, transform, device = cargar_extractor()
kb = cargar_base()
clf = cargar_clasificador()

# --- BARRA LATERAL ---
with st.sidebar:
    st.header("Estado del modelo")
    st.metric("Imágenes aprendidas", len(kb["labels"]))
    st.metric("Variedades registradas", len(set(kb["labels"])))
    st.metric("Correcciones humanas", kb["correcciones"])

    st.divider()
    st.subheader("Cargar dataset (.zip)")
    st.caption(
        "Comprime en un .zip la carpeta que contiene tus subcarpetas por variedad y súbelo aquí."
    )
    archivo_zip = st.file_uploader(
        "Archivo .zip de variedades",
        type=["zip"],
    )
    limite = st.number_input(
        "Límite de fotos por variedad (0 = todas)",
        min_value=0,
        value=0,
        step=5,
        help="Si tu .zip tiene miles de fotos, prueba con 10 o 20 en la nube para que sea más rápido.",
    )

    if st.button("Importar .zip y entrenar", type="primary"):
        if archivo_zip is None:
            st.warning("Primero selecciona tu archivo .zip.")
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                try:
                    with zipfile.ZipFile(io.BytesIO(archivo_zip.getvalue())) as zf:
                        zf.extractall(tmpdir)
                    kb, clf = importar_desde_directorio(
                        Path(tmpdir), int(limite), kb, extractor, transform, device
                    )
                    st.rerun()
                except zipfile.BadZipFile:
                    st.error("El archivo subido no es un .zip válido.")

    with st.expander("O importar desde carpeta local (solo en PC)"):
        ruta_local = st.text_input("Ruta de carpetas por variedad", value="papas_nativas")
        if st.button("Importar carpeta local"):
            ruta_path = Path(ruta_local)
            if not ruta_path.exists():
                st.error(f"No existe la ruta: {ruta_local}")
            else:
                kb, clf = importar_desde_directorio(
                    ruta_path, int(limite), kb, extractor, transform, device
                )
                st.rerun()

# --- PANEL PRINCIPAL ---
st.title("Clasificador de Variedades de Papas Nativas (Aprendizaje Human-in-the-Loop)")

col_izq, col_der = st.columns(2)

with col_izq:
    st.subheader("1. Sube una foto de la papa")
    foto_subida = st.file_uploader(
        "Selecciona una imagen",
        type=["jpg", "jpeg", "png", "webp"],
    )
    imagen_actual = None
    if foto_subida is not None:
        imagen_actual = Image.open(foto_subida).convert("RGB")
        st.image(imagen_actual, caption="Imagen cargada")

with col_der:
    st.subheader("2. Predicción y aprendizaje")
    if imagen_actual is None:
        st.info("Sube una foto en la izquierda para clasificarla.")
    else:
        emb_actual = extraer_embedding_imagen(imagen_actual, extractor, transform, device)
        variedades_existentes = sorted(set(kb["labels"]))
        prediccion_top1 = None

        if clf is not None and len(variedades_existentes) >= 2:
            probs = clf.predict_proba(emb_actual.reshape(1, -1))[0]
            clases = clf.classes_
            top_indices = np.argsort(probs)[::-1][:3]
            prediccion_top1 = str(clases[top_indices[0]])

            st.markdown("**Top 3 predicciones:**")
            for idx in top_indices:
                nombre_var = str(clases[idx])
                confianza = float(probs[idx])
                st.write(f"**{nombre_var}** — {confianza * 100:.1f}%")
                st.progress(min(max(confianza, 0.0), 1.0))
        else:
            st.warning(
                "Aún no hay suficientes variedades entrenadas (mínimo 2). "
                "Sube tu archivo .zip en la barra lateral o registra variedades manualmente abajo."
            )

        st.divider()
        st.markdown("**Retroalimentación humana:**")
        opciones = variedades_existentes + ["+ Agregar nueva variedad..."]
        indice_default = (
            opciones.index(prediccion_top1)
            if prediccion_top1 in opciones
            else 0
        )
        seleccion = st.selectbox(
            "¿Cuál es la variedad real?",
            options=opciones,
            index=indice_default,
        )

        nueva_variedad = ""
        if seleccion == "+ Agregar nueva variedad...":
            nueva_variedad = st.text_input("Escribe el nombre de la nueva variedad").strip()

        c_btn1, c_btn2 = st.columns(2)
        confirmar = c_btn1.button("Confirmar predicción", disabled=(prediccion_top1 is None))
        corregir = c_btn2.button("Guardar corrección y aprender", type="primary")

        if confirmar or corregir:
            if confirmar:
                etiqueta_final = prediccion_top1
            elif seleccion == "+ Agregar nueva variedad...":
                etiqueta_final = nueva_variedad
            else:
                etiqueta_final = seleccion

            if not etiqueta_final:
                st.error("Escribe un nombre válido para la nueva variedad.")
            else:
                nombre_seguro = "".join(
                    c if c.isalnum() or c in ("-", "_") else "_" for c in etiqueta_final
                )
                ruta_guardado = IMG_DIR / f"{nombre_seguro}_{uuid.uuid4().hex[:8]}.jpg"
                imagen_actual.save(ruta_guardado, format="JPEG")

                if len(kb["embeddings"]) > 0:
                    kb["embeddings"] = np.vstack([kb["embeddings"], emb_actual.reshape(1, -1)])
                else:
                    kb["embeddings"] = emb_actual.reshape(1, -1)
                kb["labels"].append(etiqueta_final)
                kb["correcciones"] += 1

                entrenar_y_guardar(kb)
                st.success(f"Guardado y aprendido como: {etiqueta_final}")
                st.rerun()
