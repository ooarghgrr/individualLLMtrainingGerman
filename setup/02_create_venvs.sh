#!/usr/bin/env bash
# =============================================================
# 02_create_venvs.sh
# Legt zwei strikt getrennte virtuelle Python-Umgebungen an:
#   - venv-finetune  -> Unsloth, PEFT, transformers (gepinnt)
#   - venv-llamacpp  -> llama.cpp-Konvertierungsabhängigkeiten (frisch)
# Die Trennung verhindert Versionskonflikte zwischen den beiden Pipelines.
#
# Ausführung: bash setup/02_create_venvs.sh
# =============================================================

set -euo pipefail

# Pfade aus Umgebungsvariablen (über .env) oder Defaults
VENV_FINETUNE="${VENV_FINETUNE:-${HOME}/venv-finetune}"
VENV_LLAMACPP="${VENV_LLAMACPP:-${HOME}/venv-llamacpp}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${HOME}/llama.cpp}"

# =============================================================
# 1) venv-finetune
# =============================================================
echo "==> venv-finetune anlegen unter ${VENV_FINETUNE}"
if [[ -d "${VENV_FINETUNE}" ]]; then
    echo "    Existiert bereits — überspringe Erstellung."
else
    python3 -m venv "${VENV_FINETUNE}"
fi

# shellcheck disable=SC1091
source "${VENV_FINETUNE}/bin/activate"
pip install --upgrade pip setuptools wheel

echo "==> PyTorch mit CUDA 12.8 (Blackwell-Support)"
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

echo "==> Unsloth und Fine-Tuning-Stack"
pip install \
    "unsloth>=2025.10" \
    "trl>=0.12,<0.16" \
    "transformers>=4.46,<4.55" \
    "peft>=0.13" \
    "datasets>=3.0" \
    "bitsandbytes>=0.44" \
    "accelerate>=1.0" \
    "requests>=2.31"

# Flash Attention optional (kompiliert lange, beschleunigt aber Attention)
echo "==> Flash Attention (optional, kann übersprungen werden)"
read -p "Flash Attention installieren? (dauert 5-10 Minuten) [y/N] " FA_ANTWORT
if [[ "${FA_ANTWORT,,}" =~ ^y(es)?$ ]]; then
    pip install flash-attn --no-build-isolation
fi

deactivate

echo "    venv-finetune fertig."
echo

# =============================================================
# 2) venv-llamacpp
# =============================================================
echo "==> venv-llamacpp anlegen unter ${VENV_LLAMACPP}"
if [[ -d "${VENV_LLAMACPP}" ]]; then
    echo "    Existiert bereits — überspringe Erstellung."
else
    python3 -m venv "${VENV_LLAMACPP}"
fi

# shellcheck disable=SC1091
source "${VENV_LLAMACPP}/bin/activate"
pip install --upgrade pip setuptools wheel

# llama.cpp klonen und kompilieren, wenn noch nicht vorhanden
if [[ ! -d "${LLAMA_CPP_DIR}" ]]; then
    echo "==> llama.cpp klonen nach ${LLAMA_CPP_DIR}"
    git clone https://github.com/ggerganov/llama.cpp "${LLAMA_CPP_DIR}"
fi

echo "==> llama.cpp Python-Abhängigkeiten"
pip install -r "${LLAMA_CPP_DIR}/requirements.txt"

echo "==> llama.cpp kompilieren (mit CUDA-Support)"
cd "${LLAMA_CPP_DIR}"
if [[ ! -f "build/bin/llama-quantize" ]]; then
    cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=ON
    cmake --build build --config Release -j "$(nproc)"
else
    echo "    Build existiert bereits — überspringe Kompilierung."
fi

deactivate

echo "    venv-llamacpp fertig."
echo

# =============================================================
# Zusammenfassung
# =============================================================
echo "============================================================="
echo "Beide venvs sind eingerichtet."
echo
echo "Aktivierung:"
echo "  source ${VENV_FINETUNE}/bin/activate   # für Training und Merge"
echo "  source ${VENV_LLAMACPP}/bin/activate   # für GGUF-Konvertierung"
echo
echo "Nächster Schritt:"
echo "  Korpus in data/korpus/ ablegen, dann scripts/01_*.py ausführen."
echo "============================================================="
