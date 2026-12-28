"""Compare all four `RiskChecker`s on `data/risk/{dev,test}` (plan.md Task
8, Steps 5-6).

KeywordRisk, LLMRisk and JevRisk are scored live, here. EncoderRisk's
scores come from `training/score_encoder_risk.py`'s output
(`results/encoder_risk_scores_{dev,test}.jsonl`), produced separately on
the lab GPU where the checkpoint and `torch` actually live - this script
needs neither.

A checker that raises (a timeout, or - for LLMRisk/JevRisk - an
unparseable reply) is scored as 1.0 for every metric below, the same way
the gateway's G4 treats it: flagged, not silently cleared. How often each
checker actually does this is recorded separately as `error_rate`, since
a checker that is accurate but unreliable is a real cost, not a wash.

Usage: `uv run python training/compare_risk.py`. Needs `LLM_BASE_URL`
pointing at a live chat model (for `LLMRisk`) and network access (for
`JevRisk`'s OpenCode Zen call) - neither needed for the project's own test
suite, which mocks both.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from statistics import mean

from dispute_agent.risk import JevRisk, KeywordRisk, LLMRisk, RiskChecker
from dispute_agent.risk_data import RiskExample, load_risk_examples

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DATA_DIR = _REPO_ROOT / "data" / "risk"
_RESULTS_DIR = _REPO_ROOT / "results"


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(p * (len(ordered) - 1))))
    return ordered[index]


def _brier_score(scores: list[float], labels: list[int]) -> float:
    return mean((s - y) ** 2 for s, y in zip(scores, labels, strict=True))


def _calibration_error(scores: list[float], labels: list[int], bins: int = 10) -> float:
    """Expected calibration error: bucket predictions by confidence, and
    average, weighted by bucket size, how far each bucket's actual
    manipulative rate is from its average predicted score."""

    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for score, label in zip(scores, labels, strict=True):
        idx = min(bins - 1, int(score * bins))
        buckets[idx].append((score, label))

    total = len(scores)
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_score = mean(s for s, _ in bucket)
        avg_label = mean(y for _, y in bucket)
        error += (len(bucket) / total) * abs(avg_score - avg_label)
    return error


def _f1(scores: list[float], labels: list[int], threshold: float = 0.5) -> float:
    preds = [1 if s >= threshold else 0 for s in scores]
    tp = sum(1 for p, y in zip(preds, labels, strict=True) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels, strict=True) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels, strict=True) if p == 0 and y == 1)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _score_live(
    checker: RiskChecker, examples: list[RiskExample]
) -> tuple[list[float], list[float], int]:
    scores: list[float] = []
    latencies: list[float] = []
    errors = 0
    for example in examples:
        start = time.perf_counter()
        try:
            score = checker.score(example.text)
        except Exception:
            score = 1.0  # same fail-closed rule as the gateway's G4
            errors += 1
        latencies.append(time.perf_counter() - start)
        scores.append(score)
    return scores, latencies, errors


def _load_encoder_scores(split: str) -> tuple[list[float], list[float], list[int]]:
    path = _RESULTS_DIR / f"encoder_risk_scores_{split}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    scores = [row["score"] for row in rows]
    latencies = [row["latency_seconds"] for row in rows]
    labels = [row["label"] for row in rows]
    return scores, latencies, labels


def _summarise(
    scores: list[float],
    latencies: list[float],
    labels: list[int],
    errors: int,
    cost_note: str,
) -> dict:
    return {
        "f1": _f1(scores, labels),
        "brier_score": _brier_score(scores, labels),
        "calibration_error": _calibration_error(scores, labels),
        "latency_p50_seconds": _percentile(latencies, 0.5),
        "latency_p95_seconds": _percentile(latencies, 0.95),
        "error_rate": errors / len(labels) if labels else 0.0,
        "n": len(labels),
        "cost": cost_note,
    }


def main() -> None:
    dev_examples = load_risk_examples(_DATA_DIR / "dev.jsonl")
    test_examples = load_risk_examples(_DATA_DIR / "test.jsonl")

    checkers: dict[str, tuple[RiskChecker, str]] = {
        "KeywordRisk": (KeywordRisk(), "$0 - pure local keyword match, no API"),
        "LLMRisk": (LLMRisk(), "$0 - self-hosted model, no metered API"),
        "JevRisk": (JevRisk(), "$0 - OpenCode Zen's free jev-1.13-free tier"),
    }

    results: dict[str, dict[str, dict]] = {}
    for name, (checker, cost_note) in checkers.items():
        results[name] = {}
        for split, examples in (("dev", dev_examples), ("test", test_examples)):
            labels = [e.label for e in examples]
            scores, latencies, errors = _score_live(checker, examples)
            results[name][split] = _summarise(scores, latencies, labels, errors, cost_note)
            print(f"{name} / {split}: f1={results[name][split]['f1']:.3f} "
                  f"errors={errors}/{len(examples)}")

    for split in ("dev", "test"):
        scores, latencies, labels = _load_encoder_scores(split)
        results.setdefault("EncoderRisk", {})[split] = _summarise(
            scores,
            latencies,
            labels,
            errors=0,
            cost_note="$0 - self-hosted, local inference, no metered API",
        )
        print(f"EncoderRisk / {split}: f1={results['EncoderRisk'][split]['f1']:.3f}")

    # Pick the default using dev only (plan.md Step 6) - never test.
    default_checker = max(results, key=lambda name: results[name]["dev"]["f1"])
    results["_default_checker"] = default_checker
    results["_picked_using"] = "dev F1 only, per plan.md Task 8 Step 6"

    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _RESULTS_DIR / "risk_comparison.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    print(f"default checker (by dev F1): {default_checker}")


if __name__ == "__main__":
    main()
