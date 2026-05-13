# Persönlicher Schreibstil — LLM-Fine-Tuning für lokale Server

Ein vollständiger, reproduzierbarer Workflow zum Fine-Tuning eines lokal laufenden
Sprachmodells (Mistral 7B Instruct v0.3) auf einen individuellen Schreibstil.
Das fertige Modell wird über Ollama bereitgestellt und kann z. B. grobe Texte
oder Stichpunkte in den Zielstil umformulieren.

Alle Daten und Skripte verbleiben auf dem eigenen Server. Es findet kein
Datenversand nach außen statt.

## Voraussetzungen (Hardware-Referenz)

| Komponente | Mindestens | Empfohlen |
|---|---|---|
| GPU | 12 GB VRAM | 16+ GB VRAM (z. B. RTX 5070 Ti, RTX 4080) |
| RAM | 32 GB | 64 GB Dual Channel |
| SSD-Speicher (frei) | 80 GB | 150+ GB |
| OS | Ubuntu 24.04 LTS | Ubuntu 24.04 LTS |
| CUDA-fähige GPU | Compute Capability ≥ 7.5 | Blackwell (sm_120) wird unterstützt |

Auf 16 GB VRAM lässt sich Mistral 7B mit LoRA komfortabel trainieren. Für 8B-Modelle
ist es knapp aber machbar; 14B+ erfordert weitere Optimierungen.

## Schnellstart in fünf Schritten

```bash
# 1. Repository klonen
git clone https://github.com/ooarghgrr/individualLLMtrainingGerman.git
cd individualLLMtrainingGerman

# 2. System einrichten (NVIDIA-Treiber, CUDA, Ollama, Open WebUI)
bash setup/01_system_setup.sh

# 3. Zwei venvs anlegen
bash setup/02_create_venvs.sh

# 4. Korpus in data/korpus/ ablegen (eine .txt-Datei pro Stilbeispiel)
#    Mindestens 200 Texte empfohlen.

# 5. Pipeline ausführen
source ~/venv-finetune/bin/activate
python scripts/01_generate_training_pairs.py
python scripts/02_split_dataset.py
python scripts/03_finetune.py
python scripts/04_merge_adapter.py

# Konvertierungs-venv aktivieren
source ~/venv-llamacpp/bin/activate
bash scripts/05_convert_to_gguf.sh

# Modell in Ollama registrieren
bash scripts/06_register_in_ollama.sh
```

Eine detaillierte, schrittweise Anleitung mit Erklärungen zu jedem Schritt
findet sich in [`docs/ANLEITUNG.md`](docs/ANLEITUNG.md).

## Repository-Struktur

```
.
├── README.md                     Diese Übersicht
├── LICENSE                       Apache 2.0
├── .gitignore                    Schließt Modelle, Korpus und Adapter aus
├── docs/
│   ├── ANLEITUNG.md              Vollständige Schritt-für-Schritt-Anleitung
│   ├── TROUBLESHOOTING.md        Bekannte Fehler und Lösungen
│   └── HARDWARE.md               Hardware-Hinweise und VRAM-Profile
├── setup/
│   ├── 01_system_setup.sh        NVIDIA-Treiber, CUDA, Ollama, Docker, WebUI
│   └── 02_create_venvs.sh        Erstellt venv-finetune und venv-llamacpp
├── scripts/
│   ├── 01_generate_training_pairs.py    Korpus -> Trainingsdaten (Reverse Instructions)
│   ├── 02_split_dataset.py              Train/Validation-Split
│   ├── 03_finetune.py                   LoRA-Training mit Unsloth
│   ├── 04_merge_adapter.py              LoRA + Basismodell -> Safetensors
│   ├── 05_convert_to_gguf.sh            Safetensors -> GGUF Q4_K_M
│   └── 06_register_in_ollama.sh         Modelfile + ollama create
├── templates/
│   └── Modelfile.template               Vorlage für das Ollama-Modelfile
├── examples/
│   ├── beispiel_korpus_eintrag.txt      Beispiel für ein Korpus-Element
│   └── beispiel_training_data.jsonl     Beispiel für eine Trainingszeile
└── data/                                Wird nicht versioniert (.gitignore)
    ├── korpus/                          Hier Stilbeispiele ablegen
    └── output/                          Trainingsdaten, Adapter, GGUFs
```

## Was nicht im Repository ist (bewusst)

- Eigene Trainingsdaten und Korpus-Texte
- Trainierte Modelle (LoRA-Adapter, gemergte Safetensors, GGUF-Dateien)
- Persönliche Pfade und Benutzernamen (werden über Umgebungsvariablen gesetzt)

## Lizenz

Apache 2.0 — siehe [LICENSE](LICENSE). Basismodell und abgeleitete Modelle
folgen der Lizenz von Mistral AI (Apache 2.0 für Mistral-7B-Instruct-v0.3).

## Unterstützung

Bei Fragen oder Fehlern: zuerst [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)
ansehen. Wenn das nicht hilft, ein Issue im Repository öffnen.
