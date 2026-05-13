# Troubleshooting

Sammlung aller bekannten Fehler aus der Pipeline-Entwicklung, mit konkreten
Lösungen. Sortiert nach Pipeline-Schritt.

---

## Allgemein

### Pfad-Probleme: `<NUTZERNAME>` oder `~` im String

**Symptom:** `FileNotFoundError`, obwohl die Datei sichtbar im Dateisystem liegt.

**Ursachen:**
- Platzhalter `<NUTZERNAME>` wurde nicht durch den echten Benutzernamen ersetzt
- `~/...` als String an Python übergeben — Python expandiert die Tilde nicht
- Skript unter falschem Nutzer (z. B. mit `sudo`) ausgeführt

**Behebung:**

```bash
# [Nutzer auf Server]
# Aktuellen Nutzer ermitteln
whoami

# Prüfen, ob Platzhalter noch im Code stehen
grep -rn "NUTZERNAME\|<LINUX-NUTZER>" scripts/ setup/
```

In den Skripten dieses Repos werden Pfade dynamisch über `Path.home()` bzw.
`$HOME` aufgelöst — Platzhalter sollten nur in `.env` auftauchen. Diese Datei
nach dem Klonen unbedingt anpassen.

---

## Schritt 1: System-Setup

### `nvidia-smi` zeigt nach Reboot keine GPU

**Mögliche Ursachen:**

1. Falsche Treiberversion. Für RTX 50-Serie (Blackwell) zwingend `570-open`.
2. Secure Boot aktiv: ungesignierter Kernel-Modul-Treiber wird blockiert.
3. Treiber-Build fehlgeschlagen (DKMS-Fehler).

**Behebung:**

```bash
# Tatsächlich installierten Treiber prüfen
dpkg -l | grep nvidia-driver

# DKMS-Status prüfen (Software-Automatismus zeigt geladene Kernel-Module)
sudo dkms status

# Bei Secure Boot: MOK-Schlüssel anlegen und beim nächsten Boot importieren
# Detaillierte Anleitung im Ubuntu-Wiki suchen.
```

---

## Schritt 5: Trainingsdaten

### `requests.exceptions.ConnectionError` zu Ollama

Das Hilfsmodell-Skript (`01_generate_training_pairs.py`) kann nicht zu Ollama
unter `http://localhost:11434` verbinden.

```bash
# Ollama-Status prüfen
sudo systemctl status ollama
# Wenn nicht aktiv:
sudo systemctl start ollama
sudo systemctl enable ollama

# Manuell testen
curl http://localhost:11434/api/tags
# Erwartet: JSON-Liste mit verfügbaren Modellen

# Hilfsmodell vorhanden?
ollama list | grep qwen3
# Wenn nicht: ollama pull qwen3:8b
```

---

## Schritt 6: Fine-Tuning

### `RuntimeError: Unsloth: You must specify a "formatting_func"`

**Ursache:** UnslothSFTTrainer akzeptiert Datensätze mit `messages`-Struktur
nicht direkt; es wird eine `formatting_func` verlangt.

**Behebung:** Das Skript `03_finetune.py` umgeht den Fehler durch
Vorab-Anwendung des Chat-Templates und zusätzliche Bereitstellung einer
`formatting_func`. Falls der Fehler dennoch auftritt: Unsloth aktualisieren:

```bash
source ~/venv-finetune/bin/activate
pip install --upgrade --force-reinstall --no-cache-dir unsloth unsloth_zoo
```

### Deprecation-Warnungen für `warmup_ratio`, `evaluation_strategy`

**Ursache:** TRL ≥ 0.12 erwartet `SFTConfig` mit `warmup_steps` und
`eval_strategy`.

**Behebung:** Bereits im Skript korrekt umgesetzt (Berechnung von
`warmup_steps` aus Datensatzgröße und Epochen). Wenn dennoch Warnungen
erscheinen: Version prüfen:

```bash
pip show trl unsloth transformers
# trl >= 0.12, transformers 4.46-4.54 empfohlen
```

### Out-of-Memory beim Training

```
torch.cuda.OutOfMemoryError: CUDA out of memory.
```

**Behebung — in `.env` anpassen:**

```bash
BATCH_SIZE=1
GRAD_ACCUM=8
MAX_SEQ_LENGTH=2048
LORA_RANK=16
```

Bei dauerhaftem Engpass: zweite Modellgröße prüfen (statt Mistral 7B
ein 3B-Modell), oder zusätzlichen RAM-Offload aktivieren.

---

## Schritt 7: Merge

### `Unsloth: No config file found - are you sure the 'model_name' is correct?`

**Ursache:** Aktuelles `FastLanguageModel.from_pretrained()` von Unsloth
unterstützt es nicht (mehr), ein reines Adapter-Verzeichnis als `model_name`
zu übergeben.

**Behebung:** Das Skript `04_merge_adapter.py` nutzt nicht Unsloth, sondern
direkt PEFT + Transformers für den Merge. Sollte der Fehler dennoch aus
einem alten Skript stammen: dort `PeftModel.from_pretrained(basismodell, adapter)`
verwenden.

### `FileNotFoundError: Keine adapter_config.json gefunden`

**Mögliche Ursachen:**

1. Pfad enthält noch Platzhalter oder Tilde
2. Skript läuft unter anderem Nutzer als das Training
3. `adapter_config.json` liegt in einem `checkpoint-*`-Unterordner statt im
   Hauptverzeichnis (das Skript fängt diesen Fall ab und nutzt den höchsten
   Checkpoint)
4. Unsichtbares Unicode-Zeichen im Dateinamen

**Diagnose:**

```bash
ls -la data/output/lora_adapter/
file data/output/lora_adapter/adapter_config.json
cat -A data/output/lora_adapter/ | head
```

### `gated repo` beim Laden von `mistralai/Mistral-7B-Instruct-v0.3`

```
You must be authenticated to access this repo.
```

**Behebung A** — HuggingFace-Login:

```bash
huggingface-cli login
# Token von https://huggingface.co/settings/tokens
# Vorher Repo-Zugriff unter https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3 freischalten
```

**Behebung B** — auf Unsloth-Mirror umstellen:

In `.env`:
```bash
BASIS_MODELL_MERGE="unsloth/mistral-7b-instruct-v0.3"
```

---

## Schritt 8: GGUF-Konvertierung

### `RuntimeError: GGUF conversion failed: Failed during download/introspection of original script`

**Ursache:** Unsloths interne `save_pretrained_gguf()`-Pipeline scheitert
beim dynamischen Laden des Konvertierungs-Skripts.

**Behebung:** Dieses Repo umgeht den Unsloth-GGUF-Pfad komplett. Stattdessen
wird in einer separaten venv (`venv-llamacpp`) das offizielle llama.cpp-Skript
`convert_hf_to_gguf.py` aufgerufen.

### `pip install -r ~/llama.cpp/requirements.txt` schlägt mit Konflikten fehl

**Ursache:** llama.cpp fordert neuere Versionen von `transformers`,
`protobuf`, `numpy` als Unsloth pinnt.

**Behebung:** Die `venv-llamacpp` ist deshalb eine separate Umgebung. In dieser
venv treten keine Konflikte auf, weil Unsloth dort nicht installiert ist.

Falls fälschlicherweise in `venv-finetune` installiert wurde:

```bash
deactivate
source ~/venv-llamacpp/bin/activate
pip install -r ~/llama.cpp/requirements.txt
```

### `llama-quantize: command not found` oder Binary fehlt

```bash
ls -la ~/llama.cpp/build/bin/llama-quantize
# Wenn nicht vorhanden: Build wiederholen
cd ~/llama.cpp
cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=ON
cmake --build build --config Release -j $(nproc)
```

### `convert_hf_to_gguf.py` vs `convert-hf-to-gguf.py`

Je nach llama.cpp-Version heißt das Skript mit Unterstrichen oder
Bindestrichen. `05_convert_to_gguf.sh` prüft beide Varianten automatisch.

---

## Schritt 9: Ollama-Registrierung

### `Error: 400 Bad request: invalid model name`

**Häufigste Ursachen:**

1. `$HOME` oder `~` im Modelfile nicht expandiert
2. Relativer `FROM`-Pfad und Aufruf aus falschem Verzeichnis
3. GGUF-Datei am angegebenen Pfad nicht vorhanden
4. Modellname enthält Großbuchstaben oder verbotene Zeichen
5. Unsichtbares Zeichen im Modelfile

**Diagnose:**

```bash
# Modelfile-Inhalt zeigen
cat data/output/Modelfile

# Erwartet in FROM:
#   FROM /home/<echter-nutzer>/.../stil-mistral.Q4_K_M.gguf
# Problematisch:
#   FROM $HOME/...      <- Variable nicht expandiert
#   FROM ~/...          <- Tilde nicht expandiert
#   FROM ./...          <- relativ, ggf. falsches cwd

# GGUF-Datei prüfen
ls -lah data/output/*.gguf

# Versteckte Zeichen im Modelfile
file data/output/Modelfile
cat -A data/output/Modelfile | head -3

# Modellname-Regeln:
# Erlaubt: a-z, 0-9, -, _, .
# Verboten: Großbuchstaben, Leerzeichen, !@#$%^&*
```

**Behebung:** `06_register_in_ollama.sh` validiert Modellname und nutzt
absolute Pfade — der Fehler sollte mit diesem Skript nicht auftreten. Falls
doch: Modelfile manuell inspizieren und Variablen prüfen.

### Modell-Kollisionen bei wiederholten Iterationen

**Symptom:** `ollama create` überschreibt ein vorhandenes Modell kommentarlos.

**Behebung:** `06_register_in_ollama.sh` fragt vor Überschreiben. Manuell:

```bash
# Vor neuer Registrierung umbenennen oder löschen
ollama cp stil-mistral-v1 stil-mistral-v1-backup
ollama rm stil-mistral-v1
```

Empfohlene Namenskonvention: `stil-mistral-vN` mit hochzählender Versionsnummer
(siehe `.env.example`).

---

## Allgemeine Diagnose

### Wo liegt was?

```bash
# venvs
ls ~/venv-finetune ~/venv-llamacpp

# llama.cpp
ls ~/llama.cpp/build/bin/llama-quantize
ls ~/llama.cpp/convert_hf_to_gguf.py

# Trainings-Outputs
ls -la data/output/

# Ollama-Modelle
ollama list

# Ollama-Blob-Speicher
du -sh ~/.ollama/models/
```

### Pipeline zurücksetzen

Trainingsergebnisse löschen, ohne System neu aufzusetzen:

```bash
# [Nutzer auf Server]
# Achtung: löscht ALLE Outputs (Adapter, gemergtes Modell, GGUFs)
rm -rf data/output/*
mkdir -p data/output

# Ollama-Modell entfernen
ollama rm stil-mistral-v1
```

Wenn auch der Korpus neu aufgebaut werden soll: `data/korpus/` ebenfalls leeren.

---

## Wenn nichts hilft

1. GPU- und Speicherauslastung dokumentieren:
   ```bash
   nvidia-smi
   free -h
   df -h ~
   ```
2. Versionen aller relevanten Komponenten dokumentieren:
   ```bash
   source ~/venv-finetune/bin/activate
   pip show unsloth trl transformers peft torch
   ```
3. Genaue Fehlermeldung und Skriptaufruf aufzeichnen
4. Issue im Repository öffnen mit diesen Informationen
