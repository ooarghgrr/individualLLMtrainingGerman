#!/usr/bin/env python3
"""
02_split_dataset.py
-------------------
Teilt die generierten Trainingsdaten in Train- und Validation-Split.

Ausführung:
    source ~/venv-finetune/bin/activate
    set -a; source .env; set +a
    python scripts/02_split_dataset.py
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

# =============================================================
# Konfiguration aus Umgebung
# =============================================================
PROJEKT_ROOT = Path(os.environ.get("PROJEKT_ROOT", Path(__file__).resolve().parent.parent))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJEKT_ROOT / "data" / "output"))

EINGABE_JSONL = OUTPUT_DIR / "training_data.jsonl"
TRAIN_AUSGABE = OUTPUT_DIR / "train.jsonl"
VAL_AUSGABE = OUTPUT_DIR / "val.jsonl"

VAL_ANTEIL = float(os.environ.get("VAL_ANTEIL", "0.1"))
SEED = int(os.environ.get("SEED", "42"))


def main() -> int:
    if not EINGABE_JSONL.exists():
        print(f"FEHLER: Eingabedatei nicht gefunden: {EINGABE_JSONL}", file=sys.stderr)
        print("Tipp: Erst scripts/01_generate_training_pairs.py ausführen.", file=sys.stderr)
        return 1

    random.seed(SEED)
    zeilen = [z for z in EINGABE_JSONL.read_text(encoding="utf-8").splitlines() if z.strip()]
    if len(zeilen) < 10:
        print(f"WARNUNG: Nur {len(zeilen)} Trainingsbeispiele — empfohlen sind 100+.")

    random.shuffle(zeilen)
    schnitt = max(1, int(len(zeilen) * (1 - VAL_ANTEIL)))

    TRAIN_AUSGABE.write_text("\n".join(zeilen[:schnitt]) + "\n", encoding="utf-8")
    VAL_AUSGABE.write_text("\n".join(zeilen[schnitt:]) + "\n", encoding="utf-8")

    print(f"Train: {schnitt} Beispiele -> {TRAIN_AUSGABE}")
    print(f"Val:   {len(zeilen) - schnitt} Beispiele -> {VAL_AUSGABE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
