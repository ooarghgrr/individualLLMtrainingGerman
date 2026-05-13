# Hardware-Hinweise

## Referenzkonfiguration

Diese Pipeline wurde entwickelt und getestet auf:

| Komponente | Modell |
|---|---|
| GPU | NVIDIA RTX 5070 Ti, 16 GB GDDR7, Blackwell (sm_120) |
| CPU | AMD Ryzen 9 9950X, 16 Kerne / 32 Threads |
| RAM | 64 GB DDR5 Dual Channel (Upgrade ab Werk-32-GB-Single-Channel) |
| SSD | 2 TB NVMe (PCIe 4.0) |
| OS | Ubuntu 24.04 LTS Server |
| Treiber | NVIDIA 570-open |
| CUDA | 12.8 |

## VRAM-Profile

Das Hauptlimit beim Fine-Tuning ist VRAM. Folgende Profile sind erprobt:

### 16 GB VRAM (z. B. RTX 5070 Ti, RTX 4080)

**Default-Konfiguration des Repos.**

```bash
BATCH_SIZE=2
GRAD_ACCUM=4
MAX_SEQ_LENGTH=4096
LORA_RANK=32
```

- Effektive Batch Size = 8
- VRAM-Auslastung beim Training: ~10–12 GB
- VRAM-Auslastung beim Merge: ~14–16 GB
- Modellgröße: Mistral 7B bequem, 8B knapp, 14B mit Optimierungen

### 12 GB VRAM (z. B. RTX 3060 12 GB, RTX 4070)

```bash
BATCH_SIZE=1
GRAD_ACCUM=8
MAX_SEQ_LENGTH=2048
LORA_RANK=16
```

- Effektive Batch Size = 8
- Merge erfordert `device_map="cpu"`-Fallback (Skript anpassen)

### 24 GB VRAM (z. B. RTX 3090, RTX 4090, RTX 5090)

```bash
BATCH_SIZE=4
GRAD_ACCUM=2
MAX_SEQ_LENGTH=8192
LORA_RANK=64
```

- Schnelleres Training durch größere Batches
- 14B-Modelle ebenfalls möglich

## RAM-Bedarf

| Aufgabe | Minimum | Empfohlen |
|---|---|---|
| Trainingsdaten-Generierung | 8 GB | 16 GB |
| Fine-Tuning | 16 GB | 32 GB |
| Merge (bf16) | 16 GB | 32 GB |
| GGUF-Konvertierung | 16 GB | 32 GB |

**Wichtig:** Dual Channel bringt deutlichen Geschwindigkeitsvorteil gegenüber
Single Channel. Bei 32 GB Single-Channel-RAM kann es beim Merge zu OOM kommen
— Upgrade auf 64 GB Dual Channel ist empfohlen.

## SSD-Bedarf

| Element | Größe |
|---|---|
| Ubuntu + CUDA + Tools | ~30 GB |
| llama.cpp + Build | ~3 GB |
| Modell-Caches (HuggingFace) | ~30 GB |
| LoRA-Adapter | ~150 MB |
| Gemergtes Modell (bf16) | ~14 GB |
| Zwischen-GGUF (bf16) | ~14 GB |
| Endgültiges GGUF (Q4_K_M) | ~4.4 GB |
| Ollama-Blob-Speicher | ~4.4 GB pro Modell |
| Trainingsdaten | < 100 MB |

**Empfehlung:** Mindestens 150 GB freier Speicher; bei Iterationen mehr.

## CPU-Bedarf

Das Training läuft auf der GPU; die CPU ist hauptsächlich für Daten-Vorverarbeitung
und Tokenisierung relevant. Ein moderner 8-Kern-Prozessor reicht aus. Mehr Kerne
beschleunigen:
- llama.cpp-Kompilierung
- Quantisierungsschritt (llama-quantize ist Multi-Threaded)
- Datensatz-Mapping (`dataset.map(batched=True)`)

## Kühlung und Stromversorgung

- GPU sollte unter 80 °C bleiben — sonst Throttling
- Netzteil: für RTX 5070 Ti mindestens 750 W (empfohlen 850 W mit 12VHPWR)
- Bei aktivem Training: GPU-Lüfter manuell auf Performance-Profil setzen,
  falls der Hersteller-Zero-Fan-Modus die Temperatur über Grenzwerte steigen lässt

## Multi-GPU

Diese Pipeline ist nicht für Multi-GPU optimiert. Bei Verfügbarkeit mehrerer GPUs:
- `device_map="auto"` in `04_merge_adapter.py` nutzt automatisch alle sichtbaren GPUs
- Für verteiltes Training muss `03_finetune.py` auf `accelerate` umgestellt werden
- Unsloth hat eingeschränkte Multi-GPU-Unterstützung; ggf. auf reine HuggingFace-Pipeline
  ausweichen
