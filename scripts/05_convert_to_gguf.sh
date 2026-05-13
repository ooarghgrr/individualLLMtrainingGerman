#!/usr/bin/env bash
# =============================================================
# 05_convert_to_gguf.sh
# Konvertiert das gemergte Safetensors-Modell in das GGUF-Format
# für Ollama / llama.cpp. Erzeugt eine Zwischendatei in bf16 und
# quantisiert anschließend auf das Zielformat (Default: q4_k_m).
#
# Voraussetzung: venv-llamacpp aktiviert (siehe setup/02_create_venvs.sh).
#
# Ausführung:
#     source ~/venv-llamacpp/bin/activate
#     set -a; source .env; set +a
#     bash scripts/05_convert_to_gguf.sh
# =============================================================

set -euo pipefail

# --- Konfiguration aus Umgebung ---
PROJEKT_ROOT="${PROJEKT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJEKT_ROOT}/data/output}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${HOME}/llama.cpp}"
QUANT_METHOD="${QUANT_METHOD:-q4_k_m}"

MERGED_DIR="${OUTPUT_DIR}/merged_16bit"
BF16_GGUF="${OUTPUT_DIR}/stil-mistral.bf16.gguf"
ZIEL_GGUF="${OUTPUT_DIR}/stil-mistral.${QUANT_METHOD^^}.gguf"

# --- Vorbedingungen prüfen ---
if [[ ! -d "${MERGED_DIR}" ]]; then
    echo "FEHLER: Gemergtes Modell fehlt: ${MERGED_DIR}" >&2
    echo "Tipp: scripts/04_merge_adapter.py vorher ausführen." >&2
    exit 1
fi

if [[ ! -d "${LLAMA_CPP_DIR}" ]]; then
    echo "FEHLER: llama.cpp nicht gefunden in ${LLAMA_CPP_DIR}" >&2
    echo "Tipp: setup/02_create_venvs.sh erneut ausführen." >&2
    exit 1
fi

# Konvertierungs-Skript: in neueren Versionen mit Unterstrichen,
# in älteren mit Bindestrichen. Beide Varianten unterstützen.
CONVERT_SCRIPT=""
for kandidat in "convert_hf_to_gguf.py" "convert-hf-to-gguf.py"; do
    if [[ -f "${LLAMA_CPP_DIR}/${kandidat}" ]]; then
        CONVERT_SCRIPT="${LLAMA_CPP_DIR}/${kandidat}"
        break
    fi
done
if [[ -z "${CONVERT_SCRIPT}" ]]; then
    echo "FEHLER: convert_hf_to_gguf.py nicht in ${LLAMA_CPP_DIR} gefunden." >&2
    exit 1
fi

QUANT_BIN="${LLAMA_CPP_DIR}/build/bin/llama-quantize"
if [[ ! -x "${QUANT_BIN}" ]]; then
    echo "FEHLER: llama-quantize-Binary fehlt: ${QUANT_BIN}" >&2
    echo "Tipp: cmake-Build neu ausführen (setup/02_create_venvs.sh)." >&2
    exit 1
fi

echo "Eingabe:      ${MERGED_DIR}"
echo "bf16-GGUF:    ${BF16_GGUF}"
echo "Ziel-GGUF:    ${ZIEL_GGUF}"
echo "Quantisierung: ${QUANT_METHOD}"
echo

# --- 1. bf16-GGUF erzeugen ---
echo "==> Schritt 1: HF-Safetensors -> bf16-GGUF"
python "${CONVERT_SCRIPT}" "${MERGED_DIR}" \
    --outfile "${BF16_GGUF}" \
    --outtype bf16

echo
echo "bf16-GGUF erzeugt:"
ls -lah "${BF16_GGUF}"

# --- 2. Quantisierung ---
echo
echo "==> Schritt 2: Quantisierung auf ${QUANT_METHOD}"
"${QUANT_BIN}" "${BF16_GGUF}" "${ZIEL_GGUF}" "${QUANT_METHOD}"

echo
echo "Quantisiertes GGUF erzeugt:"
ls -lah "${ZIEL_GGUF}"

# --- 3. Aufräumen (optional) ---
echo
read -p "bf16-Zwischendatei löschen? (spart ~14 GB) [y/N] " ANTWORT
if [[ "${ANTWORT,,}" =~ ^y(es)?$ ]]; then
    rm "${BF16_GGUF}"
    echo "bf16-Datei gelöscht."
fi

echo
echo "============================================================="
echo "GGUF-Konvertierung abgeschlossen."
echo "Datei:  ${ZIEL_GGUF}"
echo
echo "Nächster Schritt: bash scripts/06_register_in_ollama.sh"
echo "============================================================="
