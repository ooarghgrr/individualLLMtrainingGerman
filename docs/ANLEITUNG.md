# Vollständige Anleitung: Stil-Fine-Tuning von Mistral 7B

Dieses Dokument führt schrittweise durch den gesamten Workflow — von der
Server-Einrichtung bis zum fertigen, in Ollama nutzbaren Modell.

**Übersicht der Schritte:**

1. [System einrichten](#1-system-einrichten)
2. [Zwei virtuelle Umgebungen anlegen](#2-zwei-virtuelle-umgebungen-anlegen)
3. [Persönliche Konfiguration setzen](#3-persönliche-konfiguration-setzen)
4. [Korpus vorbereiten](#4-korpus-vorbereiten)
5. [Trainingsdaten erzeugen und splitten](#5-trainingsdaten-erzeugen-und-splitten)
6. [Fine-Tuning](#6-fine-tuning)
7. [Adapter mergen](#7-adapter-mergen)
8. [GGUF-Konvertierung](#8-gguf-konvertierung)
9. [In Ollama registrieren](#9-in-ollama-registrieren)
10. [Nutzung und Test](#10-nutzung-und-test)

Stakeholder-Konventionen:
- **[Nutzer auf Server]** — manuelle Aktion vom Nutzer am Server (per SSH oder direkt)
- **[Nutzer auf Client]** — manuelle Aktion am Arbeitsplatzrechner (z. B. Browser)
- **[Code-Automatismus]** — wird vom Skript intern erledigt
- **[Software-Automatismus]** — durch ein Tool (Ollama, Docker, systemd) erledigt
- `<PLATZHALTER>` — vom Nutzer zu ersetzen

---

## 1. System einrichten

**[Nutzer auf Server]** Auf einem frisch installierten Ubuntu 24.04 LTS:

```bash
# Repository klonen -- ANPASSEN
git clone https://github.com/ooarghgrr/individualLLMtrainingGerman
cd individualLLMtrainingGerman

# Setup-Skript ausführen (installiert NVIDIA-Treiber, CUDA, Docker, Ollama)
bash setup/01_system_setup.sh
```

Das Skript fragt einmalig nach sudo-Passwort und optional, ob Open WebUI
gestartet werden soll. Nach Abschluss:

```bash
# Neustarten, damit der NVIDIA-Treiber geladen wird
sudo reboot
```

**[Nutzer auf Server]** Nach dem Neustart Treiber prüfen:

```bash
nvidia-smi
# Erwartet: NVIDIA-Treiber-Version 570.x, CUDA 12.8, GPU sichtbar
```

Wenn `nvidia-smi` keine GPU zeigt: siehe [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

---

## 2. Zwei virtuelle Umgebungen anlegen

Die Pipeline nutzt zwei strikt getrennte Python-Umgebungen, weil Unsloth
und llama.cpp inkompatible Versionsanforderungen an `transformers`,
`protobuf` und `numpy` haben.

**[Nutzer auf Server]**

```bash
cd <REPO-NAME>
bash setup/02_create_venvs.sh
```

Das Skript:
- legt `~/venv-finetune` mit PyTorch, Unsloth, TRL, PEFT an,
- legt `~/venv-llamacpp` an,
- klont und kompiliert `~/llama.cpp` mit CUDA-Support.

Die Kompilierung von llama.cpp dauert je nach CPU 5–15 Minuten. Flash
Attention für Unsloth ist optional und kann übersprungen werden.

---

## 3. Persönliche Konfiguration setzen

Alle benutzer- und pfadspezifischen Werte werden über eine `.env`-Datei
gesetzt, die nicht versioniert wird.

**[Nutzer auf Server]**

```bash
cd <REPO-NAME>
cp .env.example .env

# .env mit einem Editor öffnen und folgende Platzhalter ersetzen:
#   <LINUX-NUTZER>  -> der eigene Linux-Benutzername (output von 'whoami')
#   <REPO-ORDNER>   -> Verzeichnisname dieses Repositorys
nano .env
```

Beispielwerte für einen Benutzer namens `max`, der das Repo nach
`/home/max/stil-finetune/` geklont hat:

```bash
PROJEKT_ROOT="/home/max/stil-finetune"
VENV_FINETUNE="/home/max/venv-finetune"
VENV_LLAMACPP="/home/max/venv-llamacpp"
LLAMA_CPP_DIR="/home/max/llama.cpp"
OLLAMA_MODELL_NAME="stil-mistral-v1"
```

**[Nutzer auf Server]** Die Variablen müssen pro Terminal-Sitzung in die
Umgebung geladen werden, bevor die Skripte aufgerufen werden:

```bash
set -a; source .env; set +a
# 'set -a' macht alle definierten Variablen automatisch exportierbar
# (Software-Automatismus der Bash)
```

---

## 4. Korpus vorbereiten

**[Nutzer auf Client/Server]** Den Stilkorpus zusammenstellen:

- Eine `.txt`-Datei pro Beispieltext
- UTF-8 kodiert
- Jeweils 100–800 Wörter
- **Mindestens 100 Texte**, empfohlen 200–500

```bash
# [Nutzer auf Server]
ls data/korpus/
# Erwartet: viele *.txt-Dateien

# Beispiel-Struktur:
#   data/korpus/text_001.txt
#   data/korpus/text_002.txt
#   ...
```

Ein Beispiel-Eintrag liegt unter [`examples/beispiel_korpus_eintrag.txt`](../examples/beispiel_korpus_eintrag.txt).

**Hinweise zur Korpushygiene:**

- Tippfehler werden vom Modell mitgelernt → vorab korrigieren
- Mischtexte mehrerer Autoren vermeiden — der Stil verwässert
- Sehr kurze Texte (< 50 Zeichen) werden vom Skript automatisch übersprungen

---

## 5. Trainingsdaten erzeugen und splitten

**[Nutzer auf Server, in venv-finetune]**

```bash
source ~/venv-finetune/bin/activate
set -a; source .env; set +a

# Reverse-Instruction-Generierung: aus jedem Stiltext werden Stichpunkte
# erzeugt, die der Nutzer formuliert haben könnte. Das Hilfsmodell ist
# Qwen 3 8B via Ollama.
python scripts/01_generate_training_pairs.py

# Train/Validation-Split (Default 90/10)
python scripts/02_split_dataset.py
```

Nach diesem Schritt liegen in `data/output/`:
- `training_data.jsonl` — alle erzeugten Paare
- `train.jsonl` — Trainingsteil
- `val.jsonl` — Validierungsteil

Ein Beispiel für eine Trainingszeile findet sich in
[`examples/beispiel_training_data.jsonl`](../examples/beispiel_training_data.jsonl).

Die Generierung dauert je nach Korpusgröße 10–60 Minuten (etwa 5–15 Sek.
pro Beispiel, abhängig von Textlänge).

---

## 6. Fine-Tuning

**[Nutzer auf Server, in venv-finetune]**

```bash
source ~/venv-finetune/bin/activate
set -a; source .env; set +a

python scripts/03_finetune.py
```

In einem zweiten Terminal lässt sich parallel die GPU-Auslastung beobachten:

```bash
# [Nutzer auf Server, zweites Terminal]
watch -n 1 nvidia-smi
# Erwartung: VRAM 9-13 GB, GPU-Auslastung 80-100%, Temperatur < 80 °C
```

**Trainingsdauer (Richtwerte auf RTX 5070 Ti):**

| Korpusgröße | 3 Epochen |
|---|---|
| 200 Beispiele | 30–45 min |
| 500 Beispiele | 60–90 min |
| 1000 Beispiele | 2–3 h |

Nach Abschluss liegt der LoRA-Adapter in `data/output/lora_adapter/`.
Diese Größe (~150 MB) sollte aufbewahrt werden — sie ermöglicht später
weitere Quantisierungsvarianten, ohne neu trainieren zu müssen.

---

## 7. Adapter mergen

**[Nutzer auf Server, weiterhin in venv-finetune]**

```bash
python scripts/04_merge_adapter.py
```

Das Skript lädt das Original-Mistral-Modell in bf16, wendet den LoRA-Adapter an
und speichert das gemergte Modell als HuggingFace-Safetensors unter
`data/output/merged_16bit/`.

**Hinweis zu gated Models:** `mistralai/Mistral-7B-Instruct-v0.3` ist auf
HuggingFace gated — vor dem ersten Lauf einmalig:

```bash
# [Nutzer auf Server]
huggingface-cli login
# HuggingFace-Token eingeben (zu erstellen unter https://huggingface.co/settings/tokens)
```

Alternative ohne Login: in `.env` `BASIS_MODELL_MERGE="unsloth/mistral-7b-instruct-v0.3"`
setzen (Unsloth-Mirror, ungated, bf16).

Speicherbedarf während des Merges:
- ~14 GB Disk (gemergtes Modell)
- ~16 GB VRAM
- ~16 GB RAM

Bei knappem Speicher siehe [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

---

## 8. GGUF-Konvertierung

**[Nutzer auf Server]** venv wechseln:

```bash
source ~/venv-llamacpp/bin/activate
set -a; source .env; set +a

bash scripts/05_convert_to_gguf.sh
```

Das Skript erzeugt zwei Dateien:
- `data/output/stil-mistral.bf16.gguf` (~14 GB, Zwischenergebnis)
- `data/output/stil-mistral.Q4_K_M.gguf` (~4.4 GB, Endergebnis)

Am Ende fragt das Skript, ob die bf16-Zwischendatei gelöscht werden soll.
Wenn keine weitere Quantisierungsvariante geplant ist: ja löschen.

**Dauer:** 5–15 Minuten, abhängig von CPU und Disk-Geschwindigkeit.

---

## 9. In Ollama registrieren

**[Nutzer auf Server]**

```bash
set -a; source .env; set +a
bash scripts/06_register_in_ollama.sh
```

Das Skript:
- erzeugt ein Modelfile mit absolutem GGUF-Pfad (`[Code-Automatismus]`),
- prüft, ob der Modellname Ollamas Regeln entspricht,
- fragt vor dem Überschreiben eines bestehenden Modells nach,
- ruft `ollama create <OLLAMA_MODELL_NAME>` auf (`[Software-Automatismus]`).

Nach Abschluss:

```bash
ollama list
# Erwartet u. a.: stil-mistral-v1  (Größe ~4.4 GB)
```

---

## 10. Nutzung und Test

**[Nutzer auf Server, beliebige Konsole]**

```bash
ollama run stil-mistral-v1
```

Beispiel-Prompts im Chat:

```
Schreibe mir aus folgenden Stichpunkten einen Text in meinem Stil:
- Quartalsbericht verspätet sich
- Lieferengpass bei Komponente X
- Kunden bereits informiert
- neuer Liefertermin Mitte Juni
```

oder:

```
Schreibe folgenden Rohtext in meinem Stil um:
<beliebiger Rohtext>
```

**[Nutzer auf Client]** Bequemer per Browser:

```
http://<IP-DES-SERVERS>:3000
# IP des Servers ermitteln per: ip -4 addr show
```

Im Open-WebUI-Frontend das Modell `stil-mistral-v1` aus dem Dropdown wählen.

---

## Qualitätskontrolle und Iteration

| Symptom | Wahrscheinliche Ursache | Maßnahme |
|---|---|---|
| Modell wiederholt Korpus-Passagen wörtlich | Overfitting | Epochen reduzieren auf 2, lora_dropout auf 0.1 |
| Stil klingt wie Standard-Mistral, nicht persönlich | Underfitting | Korpus auf ≥200 Beispiele bringen, Epochen auf 4–5 |
| Antworten zu kurz | Trainingstexte zu kurz | Längere Beispiele aufnehmen |
| Modell halluziniert Fakten | Stil-Tuning lehrt nicht Fakten | Inhaltliche Vorgaben in den User-Prompt schreiben |
| VRAM Out-of-Memory | Batch oder Sequenzlänge zu groß | `BATCH_SIZE=1`, `GRAD_ACCUM=8`, `MAX_SEQ_LENGTH=2048` |

Für weitere Fehlerbilder: siehe [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

---

## Wiederverwendung des Adapters

Wenn nur eine andere Quantisierung benötigt wird (z. B. q5_k_m statt q4_k_m),
müssen Trainings-Schritte 5 und 6 nicht erneut ausgeführt werden:

```bash
source ~/venv-llamacpp/bin/activate
set -a; source .env; set +a
export QUANT_METHOD="q5_k_m"
bash scripts/05_convert_to_gguf.sh
bash scripts/06_register_in_ollama.sh
```

Der LoRA-Adapter und das gemergte Modell bleiben erhalten.

---

## Empfohlener Workflow für Iterationen

Wenn der Korpus erweitert oder der Stil verfeinert werden soll:

1. Neue Texte in `data/korpus/` hinzufügen
2. `OLLAMA_MODELL_NAME` in `.env` auf nächste Version hochzählen (z. B. `stil-mistral-v2`)
3. Alte Trainings-Outputs sichern oder löschen:
   ```bash
   mv data/output data/output-v1-archiv
   mkdir -p data/output
   ```
4. Pipeline ab Schritt 5 neu durchlaufen
5. Beide Modelle bleiben in Ollama parallel verfügbar

So ist ein direkter A/B-Vergleich zwischen Versionen möglich.
