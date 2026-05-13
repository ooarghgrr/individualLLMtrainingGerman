#!/usr/bin/env bash
# =============================================================
# 06_register_in_ollama.sh
# Erzeugt ein Ollama-Modelfile mit absolutem GGUF-Pfad und
# registriert das fertige Stil-Modell in Ollama.
#
# Ausführung:
#     set -a; source .env; set +a
#     bash scripts/06_register_in_ollama.sh
# =============================================================

set -euo pipefail

# --- Konfiguration aus Umgebung ---
PROJEKT_ROOT="${PROJEKT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJEKT_ROOT}/data/output}"
QUANT_METHOD="${QUANT_METHOD:-q4_k_m}"
OLLAMA_MODELL_NAME="${OLLAMA_MODELL_NAME:-stil-mistral-v1}"

GGUF_DATEI="${OUTPUT_DIR}/stil-mistral.${QUANT_METHOD^^}.gguf"
MODELFILE="${OUTPUT_DIR}/Modelfile"
TEMPLATE_DATEI="${PROJEKT_ROOT}/templates/Modelfile.template"

# --- Vorbedingungen ---
if [[ ! -f "${GGUF_DATEI}" ]]; then
    echo "FEHLER: GGUF-Datei nicht gefunden: ${GGUF_DATEI}" >&2
    echo "Tipp: scripts/05_convert_to_gguf.sh vorher ausführen." >&2
    exit 1
fi

if [[ ! -f "${TEMPLATE_DATEI}" ]]; then
    echo "FEHLER: Template fehlt: ${TEMPLATE_DATEI}" >&2
    exit 1
fi

# --- Validierung des Modellnamens ---
# Ollama erlaubt: a-z, 0-9, -, _, ., /. Optional :tag dahinter.
if [[ ! "${OLLAMA_MODELL_NAME}" =~ ^[a-z0-9._/-]+(:[a-z0-9._-]+)?$ ]]; then
    echo "FEHLER: Modellname '${OLLAMA_MODELL_NAME}' enthält ungültige Zeichen." >&2
    echo "Erlaubt: Kleinbuchstaben, Ziffern, '-', '_', '.', '/'." >&2
    exit 1
fi

echo "GGUF-Datei:   ${GGUF_DATEI}"
echo "Modellname:   ${OLLAMA_MODELL_NAME}"
echo

# --- Modelfile aus Template erzeugen ---
# Platzhalter im Template:
#   {{GGUF_PFAD}}  -> absoluter Pfad zur GGUF-Datei
echo "==> Modelfile erzeugen"
sed "s|{{GGUF_PFAD}}|${GGUF_DATEI}|g" "${TEMPLATE_DATEI}" > "${MODELFILE}"

echo
echo "Erzeugtes Modelfile:"
echo "-----"
cat "${MODELFILE}"
echo "-----"
echo

# --- Existierendes Modell ggf. überschreiben ---
if ollama list | grep -qE "^${OLLAMA_MODELL_NAME}(:| )"; then
    echo "Hinweis: Modell '${OLLAMA_MODELL_NAME}' existiert bereits."
    read -p "Überschreiben? [y/N] " ANTWORT
    if [[ ! "${ANTWORT,,}" =~ ^y(es)?$ ]]; then
        echo "Abbruch."
        exit 0
    fi
    ollama rm "${OLLAMA_MODELL_NAME}"
fi

# --- ollama create ---
echo "==> In Ollama registrieren"
ollama create "${OLLAMA_MODELL_NAME}" -f "${MODELFILE}"

echo
echo "==> Erfolg. Verfügbare Modelle:"
ollama list

echo
echo "============================================================="
echo "Fertig. Modell testen:"
echo "  ollama run ${OLLAMA_MODELL_NAME}"
echo
echo "Über Open WebUI:"
echo "  http://<IP-DES-SERVERS>:3000  ->  Modellauswahl  ->  ${OLLAMA_MODELL_NAME}"
echo "============================================================="
