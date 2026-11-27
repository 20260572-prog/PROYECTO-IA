import csv
import io
import json
import os
import re
import shutil
import time
import urllib.request
import zipfile
from PIL import Image
from google import genai
from google.genai import types

# ================= CONFIGURACIÓN =================
URL_GITHUB_ZIP = "PEGA_AQUI_EL_LINK_DE_TU_ZIP_EN_GITHUB"
API_KEY = "PEGA_TU_API_KEY_DE_GEMINI_AQUI"
GITHUB_TOKEN = ""         # Déjalo vacío si tu repositorio es público

MODELO = "gemini-2.5-flash"
CARPETA_TRABAJO = "dataset_github"
ZIP_LOCAL = "dataset_descargado.zip"
ZIP_SALIDA = "dataset_renombrado"  # Generará dataset_renombrado.zip

CONSERVAR_CODIGO = True   # True -> "V13_Peruanita" | False -> "Peruanita"
SOLO_SIMULAR = False      # Pon True para probar sin renombrar todavía
MUESTRAS_POR_CARPETA = 3
PAUSA_SEGUNDOS = 4
# =================================================

EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

PROMPT = """
Eres un experto agrónomo especialista en papas nativas del Perú (CIP / INIA).
Te muestro varias fotos de la MISMA variedad de papa nativa peruana.
Analiza forma del tubérculo, color de piel, distribución de colores y profundidad/color de ojos.

Identifica la variedad nativa peruana más probable (por ejemplo: Huayro, Peruanita,
Camotillo, Amarilla_Tumbay, Sumac_Soncco, Puka_Soncco, Negra_Andina, Ccompis,
Yana_Imilla, Leona, Huamantanga, Wenccos, Putis, Chaska, Qeqorani, etc.).
Si no coincide claramente con una variedad comercial conocida, asigna un nombre
descriptivo corto del morfotipo (por ejemplo: Nativa_Morada_Alargada).

Responde ÚNICAMENTE con este JSON:
{
  "variedad": "Nombre_Corto_Sin_Espacios",
  "confianza": "alta | media | baja",
  "observacion": "breve descripción de piel y forma"
}
"""


def orden_natural(texto):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", texto)]


def limpiar_nombre(nombre):
    limpio = re.sub(r'[<>:"/\\|?*]', "", nombre).strip()
    limpio = re.sub(r"\s+", "_", limpio).strip("._")
    return limpio or "Desconocida"


def normalizar_url_github(url):
    url = url.strip()
    if "github.com" in url and "/blob/" in url:
        url = url.replace("/blob/", "/raw/")
    return url


def descargar_y_descomprimir():
    if os.path.exists(CARPETA_TRABAJO):
        print(f"Usando carpeta ya descomprimida: {CARPETA_TRABAJO}")
        return

    url_descarga = normalizar_url_github(URL_GITHUB_ZIP)
    headers = {"User-Agent": "Mozilla/5.0"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"token {GITHUB_TOKEN}"

    print(f"Descargando dataset desde GitHub...\n  {url_descarga}")
    req = urllib.request.Request(url_descarga, headers=headers)
    with urllib.request.urlopen(req) as resp, open(ZIP_LOCAL, "wb") as out:
        shutil.copyfileobj(resp, out)

    if not zipfile.is_zipfile(ZIP_LOCAL):
        os.remove(ZIP_LOCAL)
        raise ValueError(
            "El enlace no devolvió un .zip válido. "
            "Verifica que la URL apunte al archivo .zip y que el repositorio sea público."
        )

    print(f"Descomprimiendo en '{CARPETA_TRABAJO}'...")
    with zipfile.ZipFile(ZIP_LOCAL, "r") as z:
        z.extractall(CARPETA_TRABAJO)
    print("Descarga y descompresión listas.")


def seleccionar_muestras(carpeta, cantidad=3):
    archivos = [
        f for f in sorted(os.listdir(carpeta))
        if f.lower().endswith(EXTENSIONES)
    ]
    if not archivos:
        return []
    paso = max(1, len(archivos) // cantidad)
    return [os.path.join(carpeta, f) for f in archivos[::paso][:cantidad]]


def encontrar_carpeta_variedades(raiz):
    mejor_dir = raiz
    max_subcarpetas = 0
    for actual, dirs, _ in os.walk(raiz):
        dirs[:] = [d for d in dirs if d != "__MACOSX" and not d.startswith(".")]
        con_imgs = sum(
            1 for d in dirs
            if seleccionar_muestras(os.path.join(actual, d), 1)
        )
        if con_imgs > max_subcarpetas:
            max_subcarpetas =
