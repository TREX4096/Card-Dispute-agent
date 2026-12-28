"""Fine-tune `answerdotai/ModernBERT-base` as a binary manipulation
classifier for `EncoderRisk` (plan.md Task 8, Step 2).

Needs the `train` dependency group (`torch`, `transformers`, `datasets`,
`accelerate`) and, in practice, a GPU - this is training code, not
something `CLAUDE.md`'s "tests run with no GPU" rule applies to. Reads
`data/risk/{train,dev}.jsonl` directly (plain JSON, one example per line)
so it has no dependency on the `dispute_agent` package being installed in
whatever environment runs it.

Usage: `python training/encoder.py` from the repo root. Writes the
fine-tuned checkpoint to `training/encoder_risk/` (loaded by
`risk.EncoderRisk`'s default constructor) and its dev metrics to
`results/encoder_risk_dev_metrics.json`. The checkpoint itself is not
committed (plan.md Task 10, Step 5's same rule: commit the config and
results, not the weights).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_DIR = _REPO_ROOT / "data" / "risk"
_CHECKPOINT_DIR = _REPO_ROOT / "training" / "encoder_risk"
_RUN_DIR = _REPO_ROOT / "training" / "encoder_risk_run"
_METRICS_PATH = _REPO_ROOT / "results" / "encoder_risk_dev_metrics.json"
_BASE_MODEL = "answerdotai/ModernBERT-base"


def _load_jsonl(path: Path) -> Dataset:
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return Dataset.from_list([{"text": r["text"], "label": r["label"]} for r in rows])


def _compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "f1": f1_score(labels, preds),
        "precision": precision_score(labels, preds),
        "recall": recall_score(labels, preds),
        "accuracy": float((preds == labels).mean()),
    }


def main() -> None:
    train_ds = _load_jsonl(_DATA_DIR / "train.jsonl")
    dev_ds = _load_jsonl(_DATA_DIR / "dev.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(_BASE_MODEL)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=256, padding="max_length")

    train_ds = train_ds.map(tokenize, batched=True)
    dev_ds = dev_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(_BASE_MODEL, num_labels=2)

    args = TrainingArguments(
        output_dir=str(_RUN_DIR),
        num_train_epochs=5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=10,
        report_to=[],
        bf16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        compute_metrics=_compute_metrics,
    )
    trainer.train()

    dev_metrics = trainer.evaluate()
    print("dev metrics:", dev_metrics)

    _CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(_CHECKPOINT_DIR))
    tokenizer.save_pretrained(str(_CHECKPOINT_DIR))

    _METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    _METRICS_PATH.write_text(json.dumps(dev_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
