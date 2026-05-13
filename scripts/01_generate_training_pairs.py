#!/usr/bin/env python3
"""
01_generate_training_pairs.py
-----------------------------
Erzeugt aus einem Stilkorpus (eine .txt-Datei pro Beispiel) Trainingsdaten
im ChatML-Format. Zu jedem Originaltext werden mit einem lokalen LLM
(via Ollama) sachliche Stichpunkte generiert, die als User-Anfrage dienen.

Ausführung:
    source ~/venv-finetune/bin/activate
    set -a; source .env; set +a
    python scripts/01_generate_training_pairs.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests

# =============================================================
# Konfiguration aus Umgebung
# =============================================================
PROJEKT_ROOT = Path(os.environ.get("PROJEKT_ROOT", Path(__file__).resolve().parent.parent))
KORPUS_DIR = Path(os.environ.get("KORPUS_DIR", PROJEKT_ROOT / "data" / "korpus"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJEKT_ROOT / "data" / "output"))

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_HILFSMODELL = os.environ.get("OLLAMA_HILFSMODELL", "qwen3:8b")

SYSTEM_PROMPT = os.environ.get(
    "SYSTEM_PROMPT",
    "Du bist ein Schreibassistent, der Texte im Stil des Nutzers verfasst.",
)

AUSGABE_DATEI = OUTPUT_DIR / "training_data.jsonl"


# =============================================================
# Hilfsfunktionen (Code-Automatismus)
# =============================================================
def erzeuge_stichpunkte(text: str) -> str:
    """Lässt das Hilfsmodell aus einem Text 3-6 Stichpunkte erzeugen."""
    prompt = (
        "Reduziere den folgenden Text auf 3 bis 6 sachliche Stichpunkte. "
        "Gib NUR die Stichpunkte aus, jeweils mit '- ' beginnend, ohne Vorrede.\n\n"
        f"TEXT:\n{text}"
    )
    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={"model": OLLAMA_HILFSMODELL, "prompt": prompt, "stream": False},
        timeout=180,
    )
    response.raise_for_status()
    return response.json()["response"].strip()


def baue_chatml_eintrag(stichpunkte: str, originaltext: str) -> dict:
    """Erzeugt einen ChatML-Trainingseintrag mit drei Rollen."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Schreibe mir aus folgenden Stichpunkten einen Text in meinem Stil:\n"
                    f"{stichpunkte}"
                ),
            },
            {"role": "assistant", "content": originaltext},
        ]
    }


# =============================================================
# Hauptablauf
# =============================================================
def main() -> int:
    if not KORPUS_DIR.exists():
        print(f"FEHLER: Korpus-Verzeichnis nicht gefunden: {KORPUS_DIR}", file=sys.stderr)
        print("Tipp: data/korpus/ anlegen und .txt-Dateien dort ablegen.", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    korpus_dateien = sorted(KORPUS_DIR.glob("*.txt"))
    if not korpus_dateien:
        print(f"FEHLER: Keine .txt-Dateien in {KORPUS_DIR} gefunden.", file=sys.stderr)
        return 1

    print(f"Gefundene Korpus-Dateien: {len(korpus_dateien)}")
    print(f"Hilfsmodell:              {OLLAMA_HILFSMODELL}")
    print(f"Ausgabedatei:             {AUSGABE_DATEI}")
    print()

    geschrieben = 0
    uebersprungen = 0

    with AUSGABE_DATEI.open("w", encoding="utf-8") as ausgabe:
        for i, datei in enumerate(korpus_dateien, 1):
            originaltext = datei.read_text(encoding="utf-8").strip()

            if len(originaltext) < 50:
                print(f"[{i}/{len(korpus_dateien)}] {datei.name}: zu kurz, übersprungen")
                uebersprungen += 1
                continue

            try:
                stichpunkte = erzeuge_stichpunkte(originaltext)
            except Exception as e:
                print(f"[{i}/{len(korpus_dateien)}] {datei.name}: FEHLER -> {e}")
                uebersprungen += 1
                continue

            eintrag = baue_chatml_eintrag(stichpunkte, originaltext)
            ausgabe.write(json.dumps(eintrag, ensure_ascii=False) + "\n")
            geschrieben += 1
            print(f"[{i}/{len(korpus_dateien)}] {datei.name}: OK")

    print()
    print(f"Geschrieben:    {geschrieben}")
    print(f"Übersprungen:   {uebersprungen}")
    print(f"Trainingsdaten: {AUSGABE_DATEI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
