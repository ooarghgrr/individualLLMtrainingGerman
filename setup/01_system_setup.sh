#!/usr/bin/env bash
# =============================================================
# 01_system_setup.sh
# Richtet das Betriebssystem für lokales LLM-Training ein:
# NVIDIA-Treiber, CUDA, Docker, Ollama, NVIDIA Container Toolkit.
#
# Zielsystem: Ubuntu 24.04 LTS mit NVIDIA-GPU (Compute Capability >= 7.5)
# Getestet mit RTX 5000er-Serie (Blackwell, sm_120) und CUDA 12.8.
#
# Ausführung: bash setup/01_system_setup.sh
# Verlangt sudo-Rechte; fragt einmalig nach Passwort.
# =============================================================

set -euo pipefail

echo "==> System-Update"
sudo apt update
sudo apt upgrade -y

echo "==> Basis-Werkzeuge"
sudo apt install -y \
    build-essential dkms pkg-config cmake git curl wget \
    python3 python3-pip python3-venv \
    docker.io docker-compose-v2 \
    linux-headers-$(uname -r)

# --- NVIDIA-Treiber ---
# Für Blackwell (RTX 50-Serie): zwingend Treiber 570+ in der Open-Variante.
# Für ältere GPUs: 'nvidia-driver-550' oder 'nvidia-driver-535' kann ausreichen.

echo "==> NVIDIA-Treiber-Repository hinzufügen"
sudo add-apt-repository ppa:graphics-drivers/ppa -y
sudo apt update

echo "==> NVIDIA-Treiber 570 (open) installieren"
# Für RTX 50 (Blackwell): nvidia-driver-570-open
# Für RTX 40 und älter:   nvidia-driver-550 (proprietär ist üblich)
sudo apt install -y nvidia-driver-570-open

echo
echo "==> NVIDIA-Treiber-Installation abgeschlossen."
echo "    System muss neu gestartet werden, bevor CUDA geprüft werden kann."
echo "    Bitte ausführen:  sudo reboot"
echo
read -p "Jetzt fortfahren mit CUDA-Toolkit-Installation? (kann vor Reboot erfolgen) [y/N] " ANTWORT
if [[ ! "${ANTWORT,,}" =~ ^y(es)?$ ]]; then
    echo "Abbruch. Skript kann nach Reboot erneut gestartet werden."
    exit 0
fi

# --- CUDA Toolkit ---
echo "==> CUDA Toolkit 12.8 installieren"
cd /tmp
wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
sudo apt install -y cuda-toolkit-12-8

# Umgebungsvariablen für CUDA setzen (nur einmalig in ~/.bashrc anfügen)
if ! grep -q "cuda/bin" ~/.bashrc; then
    echo "==> CUDA-Pfade in ~/.bashrc eintragen"
    {
        echo ''
        echo '# CUDA Toolkit (gesetzt durch 01_system_setup.sh)'
        echo 'export PATH=/usr/local/cuda/bin:$PATH'
        echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH'
    } >> ~/.bashrc
    echo "    Bitte nach Reboot einmal 'source ~/.bashrc' ausführen."
fi

# --- Docker und NVIDIA Container Toolkit ---
echo "==> Docker-Gruppen-Mitgliedschaft für aktuellen Nutzer"
sudo usermod -aG docker "$(whoami)"
echo "    Hinweis: Erst nach erneutem Login wirksam."

echo "==> NVIDIA Container Toolkit installieren"
DISTRIBUTION=$(. /etc/os-release; echo "${ID}${VERSION_ID}")
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L "https://nvidia.github.io/libnvidia-container/${DISTRIBUTION}/libnvidia-container.list" \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
sudo apt update
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# --- Ollama ---
echo "==> Ollama installieren"
curl -fsSL https://ollama.com/install.sh | sh

echo "==> Basis-Modelle für Inferenz und Hilfsgenerierung herunterladen"
ollama pull mistral:7b
ollama pull qwen3:8b
# Optional weitere:
# ollama pull qwen2.5-coder:7b
# ollama pull llama3.1:8b

# --- Open WebUI (optional, aber empfohlen) ---
echo
read -p "Open WebUI als Docker-Container starten? [y/N] " WEBUI_ANTWORT
if [[ "${WEBUI_ANTWORT,,}" =~ ^y(es)?$ ]]; then
    docker run -d \
        --name open-webui \
        --gpus all \
        -p 3000:8080 \
        -v open-webui:/app/backend/data \
        --add-host=host.docker.internal:host-gateway \
        --restart always \
        ghcr.io/open-webui/open-webui:main
    echo "    Open WebUI läuft unter http://<IP-DES-SERVERS>:3000"
fi

echo
echo "============================================================="
echo "Setup abgeschlossen."
echo
echo "Nächste Schritte:"
echo "  1. System neu starten:    sudo reboot"
echo "  2. Treiber prüfen:        nvidia-smi"
echo "     Erwartet: NVIDIA-Treiber 570.x, CUDA 12.8, GPU sichtbar"
echo "  3. venvs anlegen:         bash setup/02_create_venvs.sh"
echo "============================================================="
