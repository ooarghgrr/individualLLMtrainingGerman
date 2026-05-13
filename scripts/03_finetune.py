#!/usr/bin/env python3
"""
03_finetune.py
--------------
Fine-Tuning von Mistral 7B Instruct v0.3 mit LoRA via Unsloth.

Wichtige Designentscheidungen:
  - Datensatz wird vorab via apply_chat_template in eine 'text'-Spalte überführt,
    um den UnslothSFTTrainer-Check "You must specify a formatting_func" zu umgehen.
  - SFTConfig statt TrainingArguments (TRL >= 0.12).
  - warmup_steps statt warmup_ratio (kein Deprecation-Warning).
  - Speichert NUR den LoRA-Adapter. GGUF-Konvertierung erfolgt separat (04_, 05_).

Ausführung:
    source ~/venv-finetune/bin/activate
    set -a; source .env; set +a
    python scripts/03_finetune.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template

# =============================================================
# Konfiguration aus Umgebung
# =============================================================
PROJEKT_ROOT = Path(os.environ.get("PROJEKT_ROOT", Path(__file__).resolve().parent.parent))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", PROJEKT_ROOT / "data" / "output"))

TRAIN_PFAD = OUTPUT_DIR / "train.jsonl"
VAL_PFAD = OUTPUT_DIR / "val.jsonl"
ADAPTER_DIR = OUTPUT_DIR / "lora_adapter"

BASIS_MODELL = os.environ.get(
    "BASIS_MODELL_TRAINING",
    "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
)

EPOCHEN = int(os.environ.get("EPOCHEN", "3"))
LERNRATE = float(os.environ.get("LERNRATE", "2e-4"))
LORA_RANK = int(os.environ.get("LORA_RANK", "32"))
MAX_SEQ_LENGTH = int(os.environ.get("MAX_SEQ_LENGTH", "4096"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
WARMUP_ANTEIL = 0.05
SEED = int(os.environ.get("SEED", "42"))


def main() -> int:
    # --- Eingabe-Existenzprüfung ---
    for p in (TRAIN_PFAD, VAL_PFAD):
        if not p.exists():
            print(f"FEHLER: Datei fehlt: {p}", file=sys.stderr)
            print("Tipp: Skripte 01 und 02 vorher ausführen.", file=sys.stderr)
            return 1

    print(f"Basismodell:    {BASIS_MODELL}")
    print(f"Adapter-Ziel:   {ADAPTER_DIR}")
    print(f"Hyperparameter: epochs={EPOCHEN}, lr={LERNRATE}, rank={LORA_RANK}")
    print()

    # --- 1. Basismodell in 4-bit laden ---
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASIS_MODELL,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    # --- 2. Chat-Template setzen ---
    tokenizer = get_chat_template(tokenizer, chat_template="mistral")

    # --- 3. LoRA-Adapter anhängen ---
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_RANK,
        lora_alpha=LORA_RANK,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    # --- 4. Datensätze laden ---
    train_ds = load_dataset("json", data_files=str(TRAIN_PFAD), split="train")
    val_ds = load_dataset("json", data_files=str(VAL_PFAD), split="train")

    # --- 5. messages -> text (umgeht formatting_func-Check) ---
    def in_text_spalte(batch):
        texte = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in batch["messages"]
        ]
        return {"text": texte}

    train_ds = train_ds.map(in_text_spalte, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(in_text_spalte, batched=True, remove_columns=val_ds.column_names)

    # --- 6. Fallback formatting_func für UnslothSFTTrainer-Strenge ---
    def formatting_func(example):
        return example["text"]

    # --- 7. warmup_steps berechnen ---
    schritte_pro_epoche = max(1, len(train_ds) // (BATCH_SIZE * GRAD_ACCUM))
    gesamt_schritte = schritte_pro_epoche * EPOCHEN
    warmup_steps = max(5, int(gesamt_schritte * WARMUP_ANTEIL))
    print(f"Gesamt-Trainingsschritte: {gesamt_schritte}, Warmup: {warmup_steps}")

    # --- 8. SFTConfig ---
    sft_config = SFTConfig(
        output_dir=str(ADAPTER_DIR),
        report_to="none",
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        eval_strategy="epoch",
        num_train_epochs=EPOCHEN,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LERNRATE,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        optim="adamw_8bit",
        seed=SEED,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
    )

    # --- 9. Trainer ---
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_config,
        formatting_func=formatting_func,
    )

    # --- 10. Training ---
    trainer.train()

    # --- 11. LoRA-Adapter speichern ---
    model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))
    print()
    print(f"Training abgeschlossen.")
    print(f"LoRA-Adapter gespeichert in: {ADAPTER_DIR}")
    print()
    print("Nächster Schritt: scripts/04_merge_adapter.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
