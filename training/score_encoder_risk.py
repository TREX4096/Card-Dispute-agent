"""Score `data/risk/{dev,test}.jsonl` with the fine-tuned EncoderRisk
checkpoint and record per-example latency (plan.md Task 8, Step 5).

Runs wherever the checkpoint and `torch`/`transformers` live - in practice
the lab GPU, not this laptop - and writes plain JSONL with no dependency on
the `dispute_agent` package, so `training/compare_risk.py` can read the
output back on a machine that has neither torch nor the checkpoint.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CHECKPOINT_DIR = _REPO_ROOT / "training" / "encoder_risk"
_DATA_DIR = _REPO_ROOT / "data" / "risk"
_OUT_DIR = _REPO_ROOT / "results"


def _load_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _predict_proba(tokenizer, model, text: str) -> float:
    encodings = tokenizer(
        text,
        truncation=True,
        max_length=256,
        stride=64,
        return_overflowing_tokens=True,
        return_tensors="pt",
    )
    encodings.pop("overflow_to_sample_mapping", None)
    with torch.no_grad():
        logits = model(**encodings).logits
    return torch.softmax(logits, dim=-1)[:, 1].max().item()


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(_CHECKPOINT_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(_CHECKPOINT_DIR)
    model.eval()

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        rows = _load_jsonl(_DATA_DIR / f"{split}.jsonl")
        out_path = _OUT_DIR / f"encoder_risk_scores_{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for row in rows:
                start = time.perf_counter()
                score = _predict_proba(tokenizer, model, row["text"])
                latency = time.perf_counter() - start
                f.write(
                    json.dumps(
                        {
                            "text": row["text"],
                            "label": row["label"],
                            "score": score,
                            "latency_seconds": latency,
                        }
                    )
                    + "\n"
                )
        print(f"wrote {out_path} ({len(rows)} examples)")


if __name__ == "__main__":
    main()
