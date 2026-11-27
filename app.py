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
ZIP_LOCAL = "papas_nativas.zip"
URL_GITHUB_ZIP = ""  # Opcional: pega aquí el link de GitHub si no tienes el zip en local
API_KEY = "PEGA_TU_API_KEY_DE_GEMINI_AQUI"
GITHUB_TOKEN = ""    # Solo si tu repo de GitHub es privado

MODELO = "gemini-2.5-flash"
CARPETA_EXTRACCION = "trabajo_papas"
ZIP_SALIDA = "papas_nativas_renombrado"  # Generará papas_nativas_renombrado.zip

CONSERVAR_CODIGO = True   # True -> "V13_Peruanita" | False -> "Peruanita"
SOLO_SIMULAR = False      # Cambia a True para probar sin renombrar carpetas
MUESTRAS_POR_CARPETA = 3
PAUSA_SEGUNDOS = 4
# =================================================

EXTENSIONES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

PROMPT = """
Eres un agrónomo especialista en papas nativas del Perú (CIP / INIA).
Te muestro varias fotos de la MISMA variedad de papa nativa peruana.
Analiza forma del tubérculo, color de piel, distribución de colores y ojos.

Identifica la variedad nativa peruana más probable (por ejemplo: Huayro, Peruanita,
Camotillo, Amarilla_Tumbay, Sumac_Soncco, Puka_Soncco, Negra_Andina, Ccompis,
Yana_Imilla, Leona, Huamantanga, Wenccos, Putis, Chaska, Qeqorani, etc.).
Si no corresponde claramente a una variedad comercial conocida, asigna un nombre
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


def preparar_dataset():
    if os.path.exists(CARPETA_EXTRACCION):
        print(f"Usando carpeta ya extraída: {CARPETA_EXTRACCION}")
        return

    if not os.path.exists(ZIP_LOCAL):
        if not URL_GITHUB_ZIP:
            raise FileNotFoundError(
                f"No se encontró '{ZIP_LOCAL}' en esta carpeta ni se configuró URL_GITHUB_ZIP."
            )
        url = normalizar_url_github(URL_GITHUB_ZIP)
        headers = {"User-Agent": "Mozilla/5.0"}
        if GITHUB_TOKEN:
            headers["Authorization"] = f"token {GITHUB_TOKEN}"
        print(f"Descargando {ZIP_LOCAL} desde GitHub...")
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req) as resp, open(ZIP_LOCAL, "wb") as out:
            shutil.copyfileobj(resp, out)

    if not zipfile.is_zipfile(ZIP_LOCAL):
        raise ValueError(f"'{ZIP_LOCAL}' no es un archivo .zip válido.")

    print(f"Descomprimiendo '{ZIP_LOCAL}'...")
    with zipfile.ZipFile(ZIP_LOCAL, "r") as z:
        z.extractall(CARPETA_EXTRACCION)


def seleccionar_muestras(carpeta, cantidad=3):
    archivos = [
        f for f in sorted(os.listdir(carpeta), key=orden_natural)
        if f.lower().endswith(EXTENSIONES)
    ]
    if not archivos:
        return []
    paso = max(1, len(archivos) // cantidad)
    return [os.path.join(carpeta, f) for f in archivos[::paso][:cantidad]]


def localizar_dataset128(raiz):
    directa = os.path.join(raiz, "dataset128x128")
    if os.path.isdir(directa):
        return directa
    for actual, dirs, _ in os.walk(raiz):
        if "dataset128x128" in dirs:
            return os.path.join(actual, "dataset128x128")
    return raiz


def cargar_imagenes(rutas):
    partes = []
    for ruta in rutas:
        with Image.open(ruta) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=92)
            partes.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))
    return partes


def identificar_variedad(client, rutas_imgs):
    contenido = [PROMPT] + cargar_imagenes(rutas_imgs)
    for intento in range(3):
        try:
            resp = client.models.generate_content(
                model=MODELO,
                contents=contenido,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            )
            texto = re.sub(r"^```json\s*|\s*```$", "", resp.text.strip())
            return json.loads(texto)
        except Exception as e:
            espera = 10 * (intento + 1)
            print(f"  Reintento {intento + 1}/3 ({e}). Esperando {espera}s...")
            time.sleep(espera)
    return {"variedad": "Sin_Identificar", "confianza": "baja", "observacion": "Error de API"}


def main():
    if "PEGA_TU_API_KEY" in API_KEY:
        raise ValueError("Pega tu API Key de Gemini en la variable API_KEY.")

    preparar_dataset()
    carpeta_base = localizar_dataset128(CARPETA_EXTRACCION)
    print(f"Carpeta de variedades: {carpeta_base}")

    csv_path = os.path.join(carpeta_base, "registro_renombrado.csv")
    procesadas = set()
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
            for fila in csv.DictReader(f):
                procesadas.add(fila["codigo_original"])
                procesadas.add(fila["nuevo_nombre"])

    subcarpetas = [
        d for d in sorted(os.listdir(carpeta_base), key=orden_natural)
        if os.path.isdir(os.path.join(carpeta_base, d))
        and d not in procesadas
        and seleccionar_muestras(os.path.join(carpeta_base, d), 1)
    ]

    print(f"Variedades pendientes: {len(subcarpetas)}")
    if not subcarpetas:
        return

    client = genai.Client(api_key=API_KEY)
    existe_csv = os.path.exists(csv_path)

    with open(csv_path, "a", encoding="utf-8-sig", newline="") as f_csv:
        writer = csv.writer(f_csv)
        if not existe_csv:
            writer.writerow(["codigo_original", "nuevo_nombre", "variedad_ia", "confianza", "observacion"])

        for i, codigo in enumerate(subcarpetas, start=1):
            ruta_actual = os.path.join(carpeta_base, codigo)
            muestras = seleccionar_muestras(ruta_actual, MUESTRAS_POR_CARPETA)

            print(f"[{i}/{len(subcarpetas)}] Analizando {codigo}...")
            res = identificar_variedad(client, muestras)

            variedad = limpiar_nombre(res.get("variedad", "Desconocida"))
            confianza = res.get("confianza", "")
            observacion = res.get("observacion", "")

            nuevo_nombre = f"{codigo}_{variedad}" if CONSERVAR_CODIGO else variedad
            ruta_nueva = os.path.join(carpeta_base, nuevo_nombre)

            if os.path.exists(ruta_nueva) and ruta_nueva.lower() != ruta_actual.lower():
                nuevo_nombre = f"{variedad}_{codigo}"
                ruta_nueva = os.path.join(carpeta_base, nuevo_nombre)

            if not SOLO_SIMULAR:
                os.rename(ruta_actual, ruta_nueva)
                estado = "RENOMBRADA"
            else:
                estado = "SIMULACIÓN"

            writer.writerow([codigo, nuevo_nombre, variedad, confianza, observacion])
            f_csv.flush()
            print(f"  {estado}: {codigo} -> {nuevo_nombre} ({confianza}) | {observacion}")
            time.sleep(PAUSA_SEGUNDOS)

    if not SOLO_SIMULAR:
        archivo_final = shutil.make_archive(ZIP_SALIDA, "zip", carpeta_base)
        print(f"\nDataset renombrado guardado en: {archivo_final}")


if __name__ == "__main__":
    main()
