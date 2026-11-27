import os
import uuid
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.models import EfficientNet_B0_Weights
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

DATA_DIR = "datos_papas"
IMG_DIR = os.path.join(DATA_DIR, "imagenes")
DB_PATH = os.path.join(DATA_DIR, "base_conocimiento.pkl")
MODEL_PATH = os.path.join(DATA_DIR, "clasificador.joblib")

os.makedirs(IMG_DIR, exist_ok=True)


@st.cache_resource
def cargar_extractor():
    weights = EfficientNet_B0_Weights.DEFAULT
    modelo = models.efficientnet_b0(weights=weights)
    modelo.classifier = nn.Identity()
    modelo.eval()
    return modelo, weights.transforms()


def obtener_embedding(imagen_pil: Image.Image) -> np.ndarray:
    modelo, transform = cargar_extractor()
    tensor = transform(imagen_pil.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        vector = modelo(tensor).squeeze(0).numpy().astype(np.float32)
    return vector


def cargar_db() -> pd.DataFrame:
    if os.path.exists(DB_PATH):
        return pd.read_pickle(DB_PATH)
    return pd.DataFrame(columns=["id", "ruta", "variedad", "embedding", "origen"])


def guardar_y_entrenar(df: pd.DataFrame):
    df.to_pickle(DB_PATH)
    if len(df["variedad"].unique()) < 2:
        return None

    X = np.vstack(df["embedding"].values)
    y = df["variedad"].values

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(max_iter=1000, C=1.0))
    ])
    clf.fit(X, y)
    joblib.dump(clf, MODEL_PATH)
    return clf


def cargar_clasificador():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


def importar_carpetas_iniciales(carpeta_raiz: str, df: pd.DataFrame, max_por_clase: int = 0) -> tuple[pd.DataFrame, int]:
    modelo, transform = cargar_extractor()
    extensiones = (".jpg", ".jpeg", ".png", ".webp")
    rutas_existentes = set(df["ruta"].tolist()) if len(df) else set()

    tareas = []
    for raiz, _, archivos in os.walk(carpeta_raiz):
        imgs = [a for a in sorted(archivos) if a.lower().endswith(extensiones)]
        if not imgs:
            continue
        variedad = os.path.basename(raiz)
        if max_por_clase > 0:
            imgs = imgs[:max_por_clase]
        for archivo in imgs:
            ruta_img = os.path.join(raiz, archivo)
            if ruta_img not in rutas_existentes:
                tareas.append((ruta_img, variedad))

    if not tareas:
        return df, 0

    barra = st.progress(0.0, text=f"Procesando 0 / {len(tareas)} imágenes...")
    nuevos = []
    batch_size = 32

    for inicio in range(0, len(tareas), batch_size):
        lote = tareas[inicio:inicio + batch_size]
        tensores = []
        validas = []

        for ruta_img, variedad in lote:
            try:
                with Image.open(ruta_img) as img:
                    tensores.append(transform(img.convert("RGB")))
                    validas.append((ruta_img, variedad))
            except Exception:
                continue

        if tensores:
            batch_tensor = torch.stack(tensores)
            with torch.no_grad():
                vectores = modelo(batch_tensor).numpy()
            for (ruta_img, variedad), emb in zip(validas, vectores):
                nuevos.append({
                    "id": str(uuid.uuid4()),
                    "ruta": ruta_img,
                    "variedad": variedad,
                    "embedding": emb.astype(np.float32),
                    "origen": "dataset_inicial"
                })

        procesadas = min(inicio + batch_size, len(tareas))
        barra.progress(procesadas / len(tareas), text=f"Procesando {procesadas} / {len(tareas)} imágenes...")

    barra.empty()

    if nuevos:
        df = pd.concat([df, pd.DataFrame(nuevos)], ignore_index=True)
        with st.spinner("Entrenando el clasificador con todas las variedades..."):
            guardar_y_entrenar(df)
    return df, len(nuevos)


st.set_page_config(page_title="Clasificador de Papas con Feedback", layout="wide")
st.title("Clasificador de Papas Nativas (Human-in-the-Loop)")

df = cargar_db()
clf = cargar_clasificador()

with st.sidebar:
    st.header("Estado del modelo")
    st.metric("Imágenes aprendidas", len(df))
    st.metric("Variedades registradas", df["variedad"].nunique() if len(df) else 0)
    correcciones = (df["origen"] == "correccion_humana").sum() if len(df) else 0
    st.metric("Correcciones humanas", int(correcciones))

    st.divider()
    st.subheader("Cargar dataset inicial")
    ruta_inicial = st.text_input("Ruta de carpetas por variedad", value="papas_nativas")
    max_por_clase = st.number_input(
        "Límite de fotos por variedad (0 = todas)",
        min_value=0,
        max_value=500,
        value=0,
        step=5
    )

    if st.button("Importar y entrenar"):
        if os.path.isdir(ruta_inicial):
            df, agregadas = importar_carpetas_iniciales(ruta_inicial, df, int(max_por_clase))
            if agregadas > 0:
                st.success(f"Se importaron {agregadas} imágenes nuevas. Total: {len(df)}")
                st.rerun()
            else:
                st.info("No se encontraron imágenes nuevas en esa ruta (o ya estaban importadas).")
        else:
            st.error("La ruta no existe. Verifica que la carpeta esté descomprimida.")

col1, col2 = st.columns([1, 1])

with col1:
    archivo = st.file_uploader("Sube una foto de la papa", type=["jpg", "jpeg", "png", "webp"])
    if archivo:
        imagen = Image.open(archivo)
        st.image(imagen, caption="Imagen cargada", use_container_width=True)

with col2:
    if archivo:
        embedding = obtener_embedding(imagen)
        prediccion_top = None

        if clf is not None:
            probs = clf.predict_proba([embedding])[0]
            clases = clf.classes_
            top_idx = np.argsort(probs)[::-1][:3]
            prediccion_top = clases[top_idx[0]]

            st.subheader("Predicción de la IA")
            for idx in top_idx:
                st.progress(float(probs[idx]), text=f"**{clases[idx]}** — {probs[idx]*100:.1f}%")
        else:
            st.warning("Aún no hay suficientes clases entrenadas. Importa tus carpetas o etiqueta al menos 2 variedades distintas.")

        st.divider()
        st.subheader("Retroalimentación humana")

        variedades_existentes = sorted(df["variedad"].unique().tolist()) if len(df) else []
        opcion_nueva = "+ Agregar nueva variedad..."
        opciones = variedades_existentes + [opcion_nueva]

        indice_defecto = (
            variedades_existentes.index(prediccion_top)
            if prediccion_top in variedades_existentes else 0
        )

        seleccion = st.selectbox("¿Cuál es la variedad real?", opciones, index=indice_defecto)
        variedad_real = seleccion
        if seleccion == opcion_nueva:
            variedad_real = st.text_input("Escribe el nombre de la nueva variedad").strip()

        c_ok, c_fix = st.columns(2)
        with c_ok:
            if prediccion_top and st.button("Confirmar predicción", use_container_width=True):
                with st.spinner("Actualizando el modelo..."):
                    img_id = str(uuid.uuid4())
                    ruta_guardada = os.path.join(IMG_DIR, f"{img_id}.jpg")
                    imagen.convert("RGB").save(ruta_guardada)
                    nuevo = pd.DataFrame([{
                        "id": img_id,
                        "ruta": ruta_guardada,
                        "variedad": prediccion_top,
                        "embedding": embedding,
                        "origen": "confirmacion_humana"
                    }])
                    df = pd.concat([df, nuevo], ignore_index=True)
                    guardar_y_entrenar(df)
                st.success(f"Confirmado como '{prediccion_top}'. Modelo actualizado.")
                st.rerun()

        with c_fix:
            if st.button("Guardar corrección y aprender", type="primary", use_container_width=True):
                if not variedad_real:
                    st.error("Ingresa un nombre de variedad válido.")
                else:
                    with st.spinner("Aprendiendo corrección..."):
                        img_id = str(uuid.uuid4())
                        ruta_guardada = os.path.join(IMG_DIR, f"{img_id}.jpg")
                        imagen.convert("RGB").save(ruta_guardada)
                        nuevo = pd.DataFrame([{
                            "id": img_id,
                            "ruta": ruta_guardada,
                            "variedad": variedad_real,
                            "embedding": embedding,
                            "origen": "correccion_humana"
                        }])
                        df = pd.concat([df, nuevo], ignore_index=True)
                        guardar_y_entrenar(df)
                    st.success(f"Corrección guardada como '{variedad_real}'. La IA ya aprendió este ejemplo.")
                    st.rerun()