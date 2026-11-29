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


def agregar_muestra(
    base: dict,
    vector: np.ndarray,
    etiqueta: str,
    es_correccion: bool = False,
    archivo: str = "",
    dificultad: float | None = None,
) -> None:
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
                "dificultad_pct": dificultad,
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
# CLASIFICACIÓN TOP-3 Y CÁLCULO DE DIFICULTAD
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


def calcular_dificultad(top3: list[tuple[str, float]]) -> tuple[float, str, str, str]:
    """
    Calcula la dificultad (0-100%) combinando:
    - Incertidumbre de la predicción principal (65%)
    - Cercanía/empate entre la 1.ª y 2.ª variedad candidata (35%)
    """
    if not top3:
        return 100.0, "🔴 Alta", "#dc2626", "No existen referencias previas en la base."

    conf1 = top3[0][1]
    conf2 = top3[1][1] if len(top3) > 1 else 0.0
    margen = max(0.0, conf1 - conf2)

    incertidumbre = 100.0 - conf1
    empate = max(0.0, 100.0 - (margen * 1.5))

    dificultad = round(min(100.0, max(0.0, (0.65 * incertidumbre) + (0.35 * empate))), 1)

    if dificultad <= 33.0:
        nivel = "🟢 Baja"
        color = "#16a34a"
        motivo = f"Separación clara frente a la segunda opción (+{margen:.1f}%)."
    elif dificultad <= 66.0:
        nivel = "🟡 Media"
        color = "#d97706"
        motivo = f"Similitud moderada con otras variedades (margen de {margen:.1f}%)."
    else:
        nivel = "🔴 Alta"
        color = "#dc2626"
        motivo = f"Alta confusión visual o baja coincidencia (margen de {margen:.1f}%)."

    return dificultad, nivel, color, motivo


def mostrar_barra_dificultad(dificultad: float, nivel: str, color: str, motivo: str) -> None:
    """Renderiza una barra visual de dificultad con color dinámico según el nivel."""
    ancho = min(max(dificultad, 0.0), 100.0)
    html = f"""
    <div style="margin-top: 10px; margin-bottom: 6px; padding: 10px 12px; border-radius: 8px;
                background-color: rgba(128, 128, 128, 0.08); border: 1px solid rgba(128, 128, 128, 0.2);">
        <div style="display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 6px;">
            <span><strong>Dificultad de calificación:</strong> {nivel}</span>
            <span style="font-weight: 700; color: {color};">{dificultad:.1f}%</span>
        </div>
        <div style="width: 100%; height: 12px; background-color: rgba(128, 128, 128, 0.22);
                    border-radius: 999px; overflow: hidden;">
            <div style="width: {ancho}%; height: 100%; background-color: {color};
                        border-radius: 999px; transition: width 0.3s ease;"></div>
        </div>
        <div style="font-size: 0.8rem; opacity: 0.8; margin-top: 5px;">{motivo}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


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
        "Porcentaje de exigencia (%)",
        min_value=10,
        max_value=95,
        value=60,
        step=5,
        help="Si la variedad principal no alcanza este porcentaje, el sistema marcará el resultado como dudoso.",
    )

    st.divider()
    st.subheader("📦 Base de conocimiento (ZIP)")

    if os.path.exists(ZIP_LOCAL_DEFECTO):
        if st.button(f"Cargar '{ZIP_LOCAL_DEFECTO}' del repositorio", use_container_width=True):
            n_ok, n_err = cargar_desde_zip(ZIP_LOCAL_DEFECTO, base, reemplazar=True)
            st.success(f"Se indexaron {n_ok} imágenes ({n_err} omitidas).")
            st.rerun()

    zip_subido = st.file_uploader("O sube un archivo ZIP con carpetas por variedad", type=["zip"])
    reemplazar_zip = st.checkbox("Reemplazar base actual al cargar ZIP", value=False)
    if zip_subido is not None:
        if st.button("Procesar ZIP subido", use_container_width=True):
            n_ok, n_err = cargar_desde_zip(zip_subido, base, reemplazar=reemplazar_zip)
            st.success(f"Se agregaron {n_ok} imágenes ({n_err} omitidas).")
            st.rerun()

    st.divider()
    st.subheader("💾 Respaldo")
    if os.path.exists(ARCHIVO_BASE):
        with open(ARCHIVO_BASE, "rb") as f:
            st.download_button(
                label="Descargar base_conocimiento.pkl",
                data=f.read(),
                file_name=ARCHIVO_BASE,
                mime="application/octet-stream",
                use_container_width=True,
            )


# ==========================================
# INTERFAZ PRINCIPAL E INDICADORES
# ==========================================
st.title("🥔 Clasificador y Calificador por Lotes de Papas Nativas")
st.caption(
    "Sube una o varias fotos de papas para analizarlas automáticamente, medir su dificultad de "
    "identificación, revisar el Top-3 y calificar cada resultado."
)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Imágenes aprendidas", f"{len(base['etiquetas']):,}")
col_m2.metric("Variedades registradas", len(variedades_unicas))
col_m3.metric("Correcciones / Calificaciones", base["correcciones"])

st.divider()

if len(base["etiquetas"]) == 0:
    st.warning(
        "La base de conocimiento está vacía. Carga un archivo ZIP desde la barra lateral "
        "o califica manualmente las imágenes que subas para empezar a entrenar el sistema."
    )

# ==========================================
# CARGA MÚLTIPLE DE IMÁGENES PARA CALIFICAR
# ==========================================
archivos_subidos = st.file_uploader(
    "📤 Sube una o varias imágenes de papas para calificar",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if archivos_subidos:
    resumen_lote = []
    lote_procesado = []

    for idx, archivo in enumerate(archivos_subidos):
        datos_bytes = archivo.getvalue()
        id_archivo = f"{archivo.name}_{len(datos_bytes)}"
        vector = extraer_caracteristicas_bytes(datos_bytes)
        top3 = predecir_top3(vector, base)
        dif_pct, dif_nivel, dif_color, dif_motivo = calcular_dificultad(top3)

        if top3:
            mejor_var, mejor_conf = top3[0]
            estado = "✅ Confiable" if mejor_conf >= exigencia else "⚠️ Revisar"
        else:
            mejor_var, mejor_conf = "Sin referencia", 0.0
            estado = "⚠️ Base vacía"

        calificada = st.session_state["calificadas_sesion"].get(id_archivo)

        resumen_lote.append(
            {
                "Archivo": archivo.name,
                "Predicción principal": mejor_var,
                "Confianza (%)": mejor_conf,
                "Dificultad (%)": dif_pct,
                "Nivel de dificultad": dif_nivel,
                "Estado": estado,
                "Calificación asignada": calificada if calificada else "Pendiente",
            }
        )
        lote_procesado.append(
            {
                "idx": idx,
                "id": id_archivo,
                "nombre": archivo.name,
                "bytes": datos_bytes,
                "vector": vector,
                "top3": top3,
                "dif_pct": dif_pct,
                "dif_nivel": dif_nivel,
                "dif_color": dif_color,
                "dif_motivo": dif_motivo,
                "estado": estado,
                "calificada": calificada,
            }
        )

    dif_promedio = sum(item["dif_pct"] for item in lote_procesado) / len(lote_procesado)
    st.subheader(f"Resultados del lote ({len(archivos_subidos)} imágenes · Dificultad promedio: {dif_promedio:.1f}%)")

    df_resumen = pd.DataFrame(resumen_lote)
    st.dataframe(
        df_resumen,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Dificultad (%)": st.column_config.ProgressColumn(
                "Dificultad (%)",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            "Confianza (%)": st.column_config.ProgressColumn(
                "Confianza (%)",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
        },
    )

    col_csv, col_aprobar = st.columns([1, 1])
    with col_csv:
        st.download_button(
            label="📥 Descargar resultados en CSV",
            data=df_resumen.to_csv(index=False).encode("utf-8-sig"),
            file_name="calificacion_papas.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_aprobar:
        pendientes_confiables = [
            item
            for item in lote_procesado
            if item["top3"] and item["top3"][0][1] >= exigencia and not item["calificada"]
        ]
        if pendientes_confiables:
            if st.button(
                f"✅ Aprobar y aprender todas las confiables ({len(pendientes_confiables)})",
                use_container_width=True,
            ):
                for item in pendientes_confiables:
                    var_ok = item["top3"][0][0]
                    agregar_muestra(
                        base,
                        item["vector"],
                        var_ok,
                        es_correccion=True,
                        archivo=item["nombre"],
                        dificultad=item["dif_pct"],
                    )
                    st.session_state["calificadas_sesion"][item["id"]] = var_ok
                st.success(f"Se aprobaron y guardaron {len(pendientes_confiables)} imágenes en la base.")
                st.rerun()

    st.divider()

    # Tarjetas individuales para revisar y calificar cada imagen
    for item in lote_procesado:
        with st.container(border=True):
            col_img, col_res, col_cal = st.columns([1, 1.5, 1.2])

            with col_img:
                st.image(item["bytes"], caption=item["nombre"], use_container_width=True)

            with col_res:
                st.markdown(f"**Análisis de `{item['nombre']}`**")
                if item["top3"]:
                    mejor_var, mejor_conf = item["top3"][0]
                    if mejor_conf >= exigencia:
                        st.success(f"Variedad probable: **{mejor_var}** ({mejor_conf:.1f}%)")
                    else:
                        st.warning(
                            f"Confianza baja ({mejor_conf:.1f}% < {exigencia}%). "
                            f"Sugerencia principal: **{mejor_var}**. Revisa y califica manualmente."
                        )

                    for puesto, (var, pct) in enumerate(item["top3"], start=1):
                        st.write(f"**{puesto}. {var}** — {pct:.1f}%")
                        st.progress(min(max(int(round(pct)), 0), 100))
                else:
                    st.info("Aún no hay variedades en la base para comparar esta imagen.")

                # Barra visual de dificultad
                mostrar_barra_dificultad(
                    item["dif_pct"],
                    item["dif_nivel"],
                    item["dif_color"],
                    item["dif_motivo"],
                )

            with col_cal:
                st.markdown("**📝 Calificar / Corregir**")

                if item["calificada"]:
                    st.success(f"Guardada como: **{item['calificada']}**")
                else:
                    opciones = []
                    if item["top3"]:
                        opciones.extend([var for var, _ in item["top3"]])
                    for v in variedades_unicas:
                        if v not in opciones:
                            opciones.append(v)
                    opciones.append("➕ Registrar nueva variedad...")

                    seleccion = st.selectbox(
                        "Selecciona la variedad correcta:",
                        options=opciones,
                        key=f"sel_{item['idx']}_{item['id']}",
                    )

                    nueva_var = ""
                    if seleccion == "➕ Registrar nueva variedad...":
                        nueva_var = st.text_input(
                            "Nombre de la nueva variedad:",
                            placeholder="Ej. Huayro, Peruanita, Ccompis...",
                            key=f"nueva_{item['idx']}_{item['id']}",
                        )

                    if st.button(
                        "Guardar calificación",
                        key=f"btn_{item['idx']}_{item['id']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        etiqueta_final = (
                            nueva_var.strip()
                            if seleccion == "➕ Registrar nueva variedad..."
                            else seleccion
                        )
                        if not etiqueta_final:
                            st.error("Escribe el nombre de la nueva variedad antes de guardar.")
                        else:
                            agregar_muestra(
                                base,
                                item["vector"],
                                etiqueta_final,
                                es_correccion=True,
                                archivo=item["nombre"],
                                dificultad=item["dif_pct"],
                            )
                            st.session_state["calificadas_sesion"][item["id"]] = etiqueta_final
                            st.rerun()import io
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


def agregar_muestra(
    base: dict,
    vector: np.ndarray,
    etiqueta: str,
    es_correccion: bool = False,
    archivo: str = "",
    dificultad: float | None = None,
) -> None:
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
                "dificultad_pct": dificultad,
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
# CLASIFICACIÓN TOP-3 Y CÁLCULO DE DIFICULTAD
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


def calcular_dificultad(top3: list[tuple[str, float]]) -> tuple[float, str, str, str]:
    """
    Calcula la dificultad (0-100%) combinando:
    - Incertidumbre de la predicción principal (65%)
    - Cercanía/empate entre la 1.ª y 2.ª variedad candidata (35%)
    """
    if not top3:
        return 100.0, "🔴 Alta", "#dc2626", "No existen referencias previas en la base."

    conf1 = top3[0][1]
    conf2 = top3[1][1] if len(top3) > 1 else 0.0
    margen = max(0.0, conf1 - conf2)

    incertidumbre = 100.0 - conf1
    empate = max(0.0, 100.0 - (margen * 1.5))

    dificultad = round(min(100.0, max(0.0, (0.65 * incertidumbre) + (0.35 * empate))), 1)

    if dificultad <= 33.0:
        nivel = "🟢 Baja"
        color = "#16a34a"
        motivo = f"Separación clara frente a la segunda opción (+{margen:.1f}%)."
    elif dificultad <= 66.0:
        nivel = "🟡 Media"
        color = "#d97706"
        motivo = f"Similitud moderada con otras variedades (margen de {margen:.1f}%)."
    else:
        nivel = "🔴 Alta"
        color = "#dc2626"
        motivo = f"Alta confusión visual o baja coincidencia (margen de {margen:.1f}%)."

    return dificultad, nivel, color, motivo


def mostrar_barra_dificultad(dificultad: float, nivel: str, color: str, motivo: str) -> None:
    """Renderiza una barra visual de dificultad con color dinámico según el nivel."""
    ancho = min(max(dificultad, 0.0), 100.0)
    html = f"""
    <div style="margin-top: 10px; margin-bottom: 6px; padding: 10px 12px; border-radius: 8px;
                background-color: rgba(128, 128, 128, 0.08); border: 1px solid rgba(128, 128, 128, 0.2);">
        <div style="display: flex; justify-content: space-between; font-size: 0.9rem; margin-bottom: 6px;">
            <span><strong>Dificultad de calificación:</strong> {nivel}</span>
            <span style="font-weight: 700; color: {color};">{dificultad:.1f}%</span>
        </div>
        <div style="width: 100%; height: 12px; background-color: rgba(128, 128, 128, 0.22);
                    border-radius: 999px; overflow: hidden;">
            <div style="width: {ancho}%; height: 100%; background-color: {color};
                        border-radius: 999px; transition: width 0.3s ease;"></div>
        </div>
        <div style="font-size: 0.8rem; opacity: 0.8; margin-top: 5px;">{motivo}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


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
        "Porcentaje de exigencia (%)",
        min_value=10,
        max_value=95,
        value=60,
        step=5,
        help="Si la variedad principal no alcanza este porcentaje, el sistema marcará el resultado como dudoso.",
    )

    st.divider()
    st.subheader("📦 Base de conocimiento (ZIP)")

    if os.path.exists(ZIP_LOCAL_DEFECTO):
        if st.button(f"Cargar '{ZIP_LOCAL_DEFECTO}' del repositorio", use_container_width=True):
            n_ok, n_err = cargar_desde_zip(ZIP_LOCAL_DEFECTO, base, reemplazar=True)
            st.success(f"Se indexaron {n_ok} imágenes ({n_err} omitidas).")
            st.rerun()

    zip_subido = st.file_uploader("O sube un archivo ZIP con carpetas por variedad", type=["zip"])
    reemplazar_zip = st.checkbox("Reemplazar base actual al cargar ZIP", value=False)
    if zip_subido is not None:
        if st.button("Procesar ZIP subido", use_container_width=True):
            n_ok, n_err = cargar_desde_zip(zip_subido, base, reemplazar=reemplazar_zip)
            st.success(f"Se agregaron {n_ok} imágenes ({n_err} omitidas).")
            st.rerun()

    st.divider()
    st.subheader("💾 Respaldo")
    if os.path.exists(ARCHIVO_BASE):
        with open(ARCHIVO_BASE, "rb") as f:
            st.download_button(
                label="Descargar base_conocimiento.pkl",
                data=f.read(),
                file_name=ARCHIVO_BASE,
                mime="application/octet-stream",
                use_container_width=True,
            )


# ==========================================
# INTERFAZ PRINCIPAL E INDICADORES
# ==========================================
st.title("🥔 Clasificador y Calificador por Lotes de Papas Nativas")
st.caption(
    "Sube una o varias fotos de papas para analizarlas automáticamente, medir su dificultad de "
    "identificación, revisar el Top-3 y calificar cada resultado."
)

col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Imágenes aprendidas", f"{len(base['etiquetas']):,}")
col_m2.metric("Variedades registradas", len(variedades_unicas))
col_m3.metric("Correcciones / Calificaciones", base["correcciones"])

st.divider()

if len(base["etiquetas"]) == 0:
    st.warning(
        "La base de conocimiento está vacía. Carga un archivo ZIP desde la barra lateral "
        "o califica manualmente las imágenes que subas para empezar a entrenar el sistema."
    )

# ==========================================
# CARGA MÚLTIPLE DE IMÁGENES PARA CALIFICAR
# ==========================================
archivos_subidos = st.file_uploader(
    "📤 Sube una o varias imágenes de papas para calificar",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
)

if archivos_subidos:
    resumen_lote = []
    lote_procesado = []

    for idx, archivo in enumerate(archivos_subidos):
        datos_bytes = archivo.getvalue()
        id_archivo = f"{archivo.name}_{len(datos_bytes)}"
        vector = extraer_caracteristicas_bytes(datos_bytes)
        top3 = predecir_top3(vector, base)
        dif_pct, dif_nivel, dif_color, dif_motivo = calcular_dificultad(top3)

        if top3:
            mejor_var, mejor_conf = top3[0]
            estado = "✅ Confiable" if mejor_conf >= exigencia else "⚠️ Revisar"
        else:
            mejor_var, mejor_conf = "Sin referencia", 0.0
            estado = "⚠️ Base vacía"

        calificada = st.session_state["calificadas_sesion"].get(id_archivo)

        resumen_lote.append(
            {
                "Archivo": archivo.name,
                "Predicción principal": mejor_var,
                "Confianza (%)": mejor_conf,
                "Dificultad (%)": dif_pct,
                "Nivel de dificultad": dif_nivel,
                "Estado": estado,
                "Calificación asignada": calificada if calificada else "Pendiente",
            }
        )
        lote_procesado.append(
            {
                "idx": idx,
                "id": id_archivo,
                "nombre": archivo.name,
                "bytes": datos_bytes,
                "vector": vector,
                "top3": top3,
                "dif_pct": dif_pct,
                "dif_nivel": dif_nivel,
                "dif_color": dif_color,
                "dif_motivo": dif_motivo,
                "estado": estado,
                "calificada": calificada,
            }
        )

    dif_promedio = sum(item["dif_pct"] for item in lote_procesado) / len(lote_procesado)
    st.subheader(f"Resultados del lote ({len(archivos_subidos)} imágenes · Dificultad promedio: {dif_promedio:.1f}%)")

    df_resumen = pd.DataFrame(resumen_lote)
    st.dataframe(
        df_resumen,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Dificultad (%)": st.column_config.ProgressColumn(
                "Dificultad (%)",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
            "Confianza (%)": st.column_config.ProgressColumn(
                "Confianza (%)",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
        },
    )

    col_csv, col_aprobar = st.columns([1, 1])
    with col_csv:
        st.download_button(
            label="📥 Descargar resultados en CSV",
            data=df_resumen.to_csv(index=False).encode("utf-8-sig"),
            file_name="calificacion_papas.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_aprobar:
        pendientes_confiables = [
            item
            for item in lote_procesado
            if item["top3"] and item["top3"][0][1] >= exigencia and not item["calificada"]
        ]
        if pendientes_confiables:
            if st.button(
                f"✅ Aprobar y aprender todas las confiables ({len(pendientes_confiables)})",
                use_container_width=True,
            ):
                for item in pendientes_confiables:
                    var_ok = item["top3"][0][0]
                    agregar_muestra(
                        base,
                        item["vector"],
                        var_ok,
                        es_correccion=True,
                        archivo=item["nombre"],
                        dificultad=item["dif_pct"],
                    )
                    st.session_state["calificadas_sesion"][item["id"]] = var_ok
                st.success(f"Se aprobaron y guardaron {len(pendientes_confiables)} imágenes en la base.")
                st.rerun()

    st.divider()

    # Tarjetas individuales para revisar y calificar cada imagen
    for item in lote_procesado:
        with st.container(border=True):
            col_img, col_res, col_cal = st.columns([1, 1.5, 1.2])

            with col_img:
                st.image(item["bytes"], caption=item["nombre"], use_container_width=True)

            with col_res:
                st.markdown(f"**Análisis de `{item['nombre']}`**")
                if item["top3"]:
                    mejor_var, mejor_conf = item["top3"][0]
                    if mejor_conf >= exigencia:
                        st.success(f"Variedad probable: **{mejor_var}** ({mejor_conf:.1f}%)")
                    else:
                        st.warning(
                            f"Confianza baja ({mejor_conf:.1f}% < {exigencia}%). "
                            f"Sugerencia principal: **{mejor_var}**. Revisa y califica manualmente."
                        )

                    for puesto, (var, pct) in enumerate(item["top3"], start=1):
                        st.write(f"**{puesto}. {var}** — {pct:.1f}%")
                        st.progress(min(max(int(round(pct)), 0), 100))
                else:
                    st.info("Aún no hay variedades en la base para comparar esta imagen.")

                # Barra visual de dificultad
                mostrar_barra_dificultad(
                    item["dif_pct"],
                    item["dif_nivel"],
                    item["dif_color"],
                    item["dif_motivo"],
                )

            with col_cal:
                st.markdown("**📝 Calificar / Corregir**")

                if item["calificada"]:
                    st.success(f"Guardada como: **{item['calificada']}**")
                else:
                    opciones = []
                    if item["top3"]:
                        opciones.extend([var for var, _ in item["top3"]])
                    for v in variedades_unicas:
                        if v not in opciones:
                            opciones.append(v)
                    opciones.append("➕ Registrar nueva variedad...")

                    seleccion = st.selectbox(
                        "Selecciona la variedad correcta:",
                        options=opciones,
                        key=f"sel_{item['idx']}_{item['id']}",
                    )

                    nueva_var = ""
                    if seleccion == "➕ Registrar nueva variedad...":
                        nueva_var = st.text_input(
                            "Nombre de la nueva variedad:",
                            placeholder="Ej. Huayro, Peruanita, Ccompis...",
                            key=f"nueva_{item['idx']}_{item['id']}",
                        )

                    if st.button(
                        "Guardar calificación",
                        key=f"btn_{item['idx']}_{item['id']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        etiqueta_final = (
                            nueva_var.strip()
                            if seleccion == "➕ Registrar nueva variedad..."
                            else seleccion
                        )
                        if not etiqueta_final:
                            st.error("Escribe el nombre de la nueva variedad antes de guardar.")
                        else:
                            agregar_muestra(
                                base,
                                item["vector"],
                                etiqueta_final,
                                es_correccion=True,
                                archivo=item["nombre"],
                                dificultad=item["dif_pct"],
                            )
                            st.session_state["calificadas_sesion"][item["id"]] = etiqueta_final
                            st.rerun()
