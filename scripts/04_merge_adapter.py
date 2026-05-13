#!/usr/bin/env python3
"""
04_merge_adapter.py
-------------------
Lädt das Original-Basismodell in bf16, wendet den LoRA-Adapter an und
speichert das gemergte Modell im HuggingFace-Safetensors-Format. Diese
Variante umgeht den Unsloth-Loader-Fehler 'No config file found', der
auftritt, wenn FastLanguageModel.from_pretrained() direkt auf ein
Adapter-Verzeichnis zeigt.

Speicherbedarf:
  - RAM:  ~16-20 GB
  - VRAM: ~14-16 GB
  - Disk: ~14 GB für das gemergte Modell

Bei knappem RAM: device_map='auto' durch device_map='cpu' ersetzen und
torch_dtype=torch.float16 setzen. Der Merge dauert auf CPU deutlich länger.

Ausführung:
    source ~/venv-finetune/bin/activate
    set -a; source .env; set +a
    python scripts/04_merge_adapter.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# =============================================================
# Konfiguration aus Umgebung
# =============================================================
PROJEKT_ROOT = Path(os.environ.get("PROJEKT_ROOT", Path(__file__).resolve().parent.parent))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJEKT_ROOT / "data" / "output"))

ADAPTER_DIR = OUTPUT_DIR / "lora_adapter"
MERGED_DIR = OUTPUT_DIR / "merged_16bit"

BASIS_MODELL_MERGE = os.environ.get(
    "BASIS_MODELL_MERGE",
    "mistralai/Mistral-7B-Instruct-v0.3",
)


def finde_adapter_pfad(adapter_dir: Path) -> Path:
    """Findet das tatsächliche Adapter-Verzeichnis.
    Fällt auf den letzten Checkpoint-Unterordner zurück, wenn die
    adapter_config.json nicht direkt im Adapter-Wurzelverzeichnis liegt.
    """
    if (adapter_dir / "adapter_config.json").exists():
        return adapter_dir

    checkpoints = sorted(
        adapter_dir.glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[1]),
    )
    if checkpoints:
        letzter = checkpoints[-1]
        print(f"Hinweis: nutze letzten Checkpoint {letzter}")
        return letzter

    raise FileNotFoundError(
        f"Keine adapter_config.json in {adapter_dir} und keine checkpoint-* darunter."
    )


def main() -> int:
    if not ADAPTER_DIR.exists():
        print(f"FEHLER: Adapter-Verzeichnis fehlt: {ADAPTER_DIR}", file=sys.stderr)
        print("Tipp: scripts/03_finetune.py vorher ausführen.", file=sys.stderr)
        return 1

    adapter_pfad = finde_adapter_pfad(ADAPTER_DIR)
    print(f"Adapter:        {adapter_pfad}")
    print(f"Basismodell:    {BASIS_MODELL_MERGE}")
    print(f"Ziel (merged):  {MERGED_DIR}")
    print()

    # --- 1. Basismodell in bf16 laden ---
    print("Lade Basismodell ...")
    basismodell = AutoModelForCausalLM.from_pretrained(
        BASIS_MODELL_MERGE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    # --- 2. Tokenizer laden (aus Adapter, sonst aus Basis) ---
    try:
        tokenizer = AutoTokenizer.from_pretrained(adapter_pfad)
        print(f"Tokenizer aus {adapter_pfad}")
    except (OSError, ValueError):
        tokenizer = AutoTokenizer.from_pretrained(BASIS_MODELL_MERGE)
        print(f"Tokenizer aus {BASIS_MODELL_MERGE} (Fallback)")

    # --- 3. LoRA-Adapter anhängen und mergen ---
    print("Wende Adapter an ...")
    modell_mit_adapter = PeftModel.from_pretrained(basismodell, str(adapter_pfad))

    print("Merge LoRA-Gewichte ins Basismodell ...")
    gemerged = modell_mit_adapter.merge_and_unload()

    # --- 4. Speichern ---
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Speichere gemergtes Modell in {MERGED_DIR} ...")
    gemerged.save_pretrained(
        str(MERGED_DIR),
        safe_serialization=True,
        max_shard_size="5GB",
    )
    tokenizer.save_pretrained(str(MERGED_DIR))

    print()
    print(f"Merge abgeschlossen: {MERGED_DIR}")
    print()
    print("Nächster Schritt: scripts/05_convert_to_gguf.sh")
    print("Dafür venv wechseln:  source ~/venv-llamacpp/bin/activate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
