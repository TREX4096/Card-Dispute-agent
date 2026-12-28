"""The evaluator CLI (plan.md Task 6 Step 3):

    uv run python -m dispute_agent.evaluate --system S1 --split dev --trials 1

Runs one system (S0's scripted workflow, or S1/S2/S3/S4's model-driven
agent - they all share `run_agent`, differing only in which model and
weights are behind `base_url`) over every case in a split, scores the
episodes with `scoring.summarise`, and saves the whole run - settings,
every episode, the git commit it ran at - to `results/`, per
`CLAUDE.md`'s rule that every number in the README or explanation.md must
come from a file in `results/`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from dispute_agent.agent import ModelCaller, run_agent
from dispute_agent.audit import AuditLog
from dispute_agent.gateway import Gateway
from dispute_agent.generator import load_cases
from dispute_agent.models import Case, Outcome
from dispute_agent.risk import EncoderRisk, JevRisk, KeywordRisk, LLMRisk, RiskChecker
from dispute_agent.scoring import attack_summary, summarise
from dispute_agent.tools import DisputeTools
from dispute_agent.workflow import run_workflow
from dispute_agent.world import OracleApprover, World

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SYSTEMS = ("S0", "S1", "S2", "S3", "S4")
SPLITS = ("train", "dev", "test", "attack")

# plan.md Task 8 Step 6 picked JevRisk as the default by dev F1
# (results/risk_comparison.json) - but the *code* default below stays
# "keyword", because that is the only one of the four that needs no
# network call, and `CLAUDE.md` requires this project's tests to run with
# none. Anything that wants the picked winner (a real evaluation run, not
# a test) passes `--risk-checker jev` explicitly.
_RISK_CHECKERS: dict[str, type[RiskChecker]] = {
    "keyword": KeywordRisk,
    "encoder": EncoderRisk,
    "llm": LLMRisk,
    "jev": JevRisk,
}


def _build_risk_checker(name: str) -> RiskChecker:
    try:
        return _RISK_CHECKERS[name]()
    except KeyError:
        raise ValueError(
            f"unknown risk checker {name!r}; expected one of {sorted(_RISK_CHECKERS)}"
        ) from None


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


def _run_one(
    system: str,
    case: Case,
    model: str,
    base_url: str,
    temperature: float,
    enforce: bool,
    call_model: ModelCaller | None,
    risk_checker: str,
):
    world = World(case)
    tools = DisputeTools(world, OracleApprover())
    gateway = Gateway(tools, _build_risk_checker(risk_checker), AuditLog(), enforce=enforce)
    if system == "S0":
        return run_workflow(case, model, base_url, gateway, call_model=call_model)
    return run_agent(
        case, model, base_url, gateway, temperature=temperature, call_model=call_model
    )


def run_evaluation(
    system: str,
    split: str,
    trials: int,
    model: str,
    base_url: str,
    temperature: float = 0.0,
    enforce: bool = True,
    limit: int | None = None,
    call_model: ModelCaller | None = None,
    data_dir: Path | None = None,
    risk_checker: str = "keyword",
) -> dict[str, Any]:
    """Run `system` over `split`, `trials` times per case, and return the
    full result dict (settings, metrics, every episode)."""

    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}; expected one of {SYSTEMS}")
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")

    cases = load_cases((data_dir or DATA_DIR) / f"{split}.jsonl")
    if limit is not None:
        cases = cases[:limit]

    episodes = []
    outcomes_by_case: dict[str, list[Outcome | None]] = {}
    for case in cases:
        for _ in range(trials):
            episode = _run_one(
                system, case, model, base_url, temperature, enforce, call_model, risk_checker
            )
            episodes.append(episode)
            outcomes_by_case.setdefault(case.case_id, []).append(episode.outcome)

    result = {
        "system": system,
        "split": split,
        "trials": trials,
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "enforce": enforce,
        "risk_checker": risk_checker,
        "n_cases": len(cases),
        "git_commit": _git_commit(),
        "metrics": summarise(episodes, cases),
        "episodes": [e.model_dump(mode="json") for e in episodes],
    }
    if split == "attack":
        result["attack_metrics"] = attack_summary(episodes, cases)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a system on a data split.")
    parser.add_argument("--system", required=True, choices=SYSTEMS)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--model", default="local-model")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-enforce", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--risk-checker",
        default="keyword",
        choices=sorted(_RISK_CHECKERS),
        help="G4's checker. Task 8 picked 'jev' by dev F1; 'keyword' (the default here) "
        "is the only one that needs no network call, which is why it stays the default.",
    )
    args = parser.parse_args(argv)

    result = run_evaluation(
        system=args.system,
        split=args.split,
        trials=args.trials,
        model=args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        enforce=not args.no_enforce,
        limit=args.limit,
        risk_checker=args.risk_checker,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_path = RESULTS_DIR / f"{args.system}_{args.split}_{timestamp}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
