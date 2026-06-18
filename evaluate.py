"""
evaluate.py — Step 7: Benchmarks + evaluation.

Runs the full multi-agent debate across all 4 topologies on
ARC-Challenge and GSM8K, then produces:
  - Accuracy comparison (Figure 2 top)
  - Token cost comparison (Figure 2 bottom)
  - Consensus trajectory plots (Figure 3)
  - A results JSON file for further analysis

Usage:
    python evaluate.py --dataset arc --n_agents 8 --n_rounds 3 --n_questions 20
    python evaluate.py --dataset gsm8k --n_agents 8 --n_rounds 3 --n_questions 20
    python evaluate.py --dataset both --n_agents 8 --n_rounds 3 --n_questions 20
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from datasets import load_dataset

from agent import Agent, extract_answer
from topology import (
    RingTopology,
    FullyConnectedTopology,
    RandomTopology,
    SmallWorldTopology,
    get_all_topologies,
)
from consensus import ConsensusTracker, consensus_score, plot_consensus, plot_entropy
from debate import Debate, DebateResult


# ── answer checking ────────────────────────────────────────────────────────────

def _norm(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r"[^\w]", "", s.lower()).strip()


def check_arc(predicted: Optional[str], correct: str) -> bool:
    """ARC: correct is a letter A/B/C/D or the text of the correct choice."""
    return _norm(predicted) == _norm(correct)


def check_gsm8k(predicted: Optional[str], correct: str) -> bool:
    """GSM8K: extract last number from both and compare."""
    def extract_number(s: str) -> Optional[str]:
        nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", s.replace(",", ""))
        return nums[-1] if nums else None

    p = extract_number(_norm(predicted) if predicted else "")
    c = extract_number(_norm(correct))
    return p is not None and c is not None and p == c


# ── dataset loaders ────────────────────────────────────────────────────────────

def load_arc(n: int = 20, seed: int = 42) -> list[dict]:
    """
    Load n questions from ARC-Challenge (test split).
    Returns list of {"question": str, "choices": str, "answer": str}
    """
    # ds = load_dataset("ai2_arc", "ARC-Challenge", split="test")
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    items = []
    for row in ds:
        labels = row["choices"]["label"]
        texts  = row["choices"]["text"]
        choices_str = "\n".join(f"{l}) {t}" for l, t in zip(labels, texts))
        items.append({
            "question": f"{row['question']}\n\n{choices_str}\n\nAnswer with the letter only.",
            "answer": row["answerKey"],
            "check": "arc",
        })
    return items


def load_gsm8k(n: int = 20, seed: int = 42) -> list[dict]:
    """
    Load n questions from GSM8K (test split).
    Returns list of {"question": str, "answer": str}
    """
    ds = load_dataset("gsm8k", "main", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    items = []
    for row in ds:
        # Ground truth: last number after ####
        answer_match = re.search(r"####\s*([\d,]+)", row["answer"])
        answer = answer_match.group(1).replace(",", "") if answer_match else row["answer"]
        items.append({
            "question": row["question"],
            "answer": answer,
            "check": "gsm8k",
        })
    return items


# ── single-topology evaluation ─────────────────────────────────────────────────

@dataclass
class TopologyResult:
    topology_name: str
    dataset: str
    n_questions: int
    n_correct: int
    accuracy: float
    total_tokens: int
    avg_tokens_per_q: float
    tracker: ConsensusTracker
    per_question: list[dict] = field(default_factory=list)


def evaluate_topology(
    topology_name: str,
    questions: list[dict],
    n_agents: int = 8,
    n_rounds: int = 3,
    verbose: bool = False,
) -> TopologyResult:
    """Run the full debate on every question for one topology."""

    TOPO_MAP = {
        "sparse":          lambda: RingTopology(n_agents),
        "random":          lambda: RandomTopology(n_agents),
        "small_world":     lambda: SmallWorldTopology(n_agents, p=0.3),
        "fully_connected": lambda: FullyConnectedTopology(n_agents),
    }

    tracker = ConsensusTracker(topology_name=topology_name)
    per_question = []
    total_correct = 0
    total_tokens = 0

    dataset_name = questions[0].get("check", "unknown")
    checker = check_arc if dataset_name == "arc" else check_gsm8k

    print(f"\n{'─'*55}")
    print(f"Topology: {topology_name:20s} | {len(questions)} questions")
    print(f"{'─'*55}")

    for qi, item in enumerate(questions):
        print(f"  Q{qi+1:02d}/{len(questions)}: ", end="", flush=True)

        # Fresh topology + debate per question
        topo = TOPO_MAP[topology_name]()
        debate = Debate(topology=topo, n_rounds=n_rounds, verbose=False)

        try:
            result: DebateResult = debate.run(item["question"])
        except Exception as e:
            print(f"ERROR: {e}")
            per_question.append({"correct": False, "predicted": None, "error": str(e)})
            continue

        # Record consensus per round
        for rnd, answers in enumerate(result.agent_answers):
            tracker.record(rnd, answers)

        # Approximate token count (4 chars ≈ 1 token)
        q_tokens = sum(
            len(a.last_response) // 4
            for a in debate.agents
        ) * (n_rounds + 1)
        total_tokens += q_tokens

        predicted = result.final_answer
        correct = checker(predicted, item["answer"])
        total_correct += int(correct)

        status = "✓" if correct else "✗"
        print(f"{status}  pred={str(predicted)[:30]:30s}  gold={item['answer']}")

        per_question.append({
            "question": item["question"][:80],
            "predicted": predicted,
            "gold": item["answer"],
            "correct": correct,
            "consensus_history": result.consensus_history,
        })

    n = len(questions)
    accuracy = total_correct / n if n else 0.0
    avg_tokens = total_tokens / n if n else 0.0

    print(f"\n  → Accuracy: {accuracy:.1%}  |  Avg tokens/Q: {avg_tokens:.0f}")

    return TopologyResult(
        topology_name=topology_name,
        dataset=dataset_name,
        n_questions=n,
        n_correct=total_correct,
        accuracy=accuracy,
        total_tokens=total_tokens,
        avg_tokens_per_q=avg_tokens,
        tracker=tracker,
        per_question=per_question,
    )


# ── Figure-2 style bar chart ───────────────────────────────────────────────────

TOPO_COLORS = {
    "random":          "#dc2626",
    "sparse":          "#16a34a",
    "small_world":     "#2563eb",
    "fully_connected": "#9333ea",
}
TOPO_LABELS = {
    "random":          "Rand",
    "sparse":          "Sparse",
    "small_world":     "Small-world",
    "fully_connected": "Fully-conn.",
}


def plot_figure2(
    results_by_dataset: dict[str, list[TopologyResult]],
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Reproduce Figure 2: accuracy (top) + token cost (bottom) per topology per dataset.
    """
    datasets = list(results_by_dataset.keys())
    topo_names = [r.topology_name for r in results_by_dataset[datasets[0]]]

    n_datasets = len(datasets)
    n_topos = len(topo_names)
    x = np.arange(n_datasets)
    width = 0.8 / n_topos

    fig, (ax_acc, ax_tok) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    for ti, topo in enumerate(topo_names):
        offset = (ti - n_topos / 2 + 0.5) * width
        acc_vals = [results_by_dataset[ds][ti].accuracy * 100 for ds in datasets]
        tok_vals = [results_by_dataset[ds][ti].avg_tokens_per_q / 1000 for ds in datasets]
        color = TOPO_COLORS.get(topo, "gray")
        label = TOPO_LABELS.get(topo, topo)

        bars_acc = ax_acc.bar(x + offset, acc_vals, width * 0.9, label=label, color=color, alpha=0.85)
        ax_tok.bar(x + offset, tok_vals, width * 0.9, color=color, alpha=0.85)

        # Value labels on bars
        for bar, val in zip(bars_acc, acc_vals):
            ax_acc.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=7)

    ax_acc.set_ylabel("Accuracy (%)", fontsize=11)
    ax_acc.set_ylim(0, 110)
    ax_acc.legend(fontsize=9, framealpha=0.9)
    ax_acc.grid(axis="y", linestyle="--", alpha=0.4)
    ax_acc.set_title("Performance of communication topologies in multi-agent debate", fontsize=11, fontweight="bold")

    ax_tok.set_ylabel("Avg tokens / question (k)", fontsize=11)
    ax_tok.set_xticks(x)
    ax_tok.set_xticklabels([d.upper() for d in datasets], fontsize=10)
    ax_tok.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[figure2] Saved → {save_path}")
    if show:
        plt.show()

    return fig


# ── main entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-agent debate evaluation")
    parser.add_argument("--dataset",     choices=["arc", "gsm8k", "both"], default="arc")
    parser.add_argument("--n_agents",    type=int, default=8)
    parser.add_argument("--n_rounds",    type=int, default=3)
    parser.add_argument("--n_questions", type=int, default=10,
                        help="Questions per dataset (keep small for API cost)")
    parser.add_argument("--topologies",  nargs="+",
                        default=["sparse", "random", "small_world", "fully_connected"])
    parser.add_argument("--output_dir",  default="results")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    # ── load questions ────────────────────────────────────────────────
    datasets_to_run: dict[str, list[dict]] = {}
    if args.dataset in ("arc", "both"):
        print("Loading ARC-Challenge …")
        datasets_to_run["arc"] = load_arc(args.n_questions, args.seed)
    if args.dataset in ("gsm8k", "both"):
        print("Loading GSM8K …")
        datasets_to_run["gsm8k"] = load_gsm8k(args.n_questions, args.seed)

    # ── run evaluations ───────────────────────────────────────────────
    results_by_dataset: dict[str, list[TopologyResult]] = {}

    for ds_name, questions in datasets_to_run.items():
        print(f"\n{'='*55}")
        print(f"Dataset: {ds_name.upper()}  |  {len(questions)} questions")
        print(f"{'='*55}")

        ds_results = []
        for topo_name in args.topologies:
            result = evaluate_topology(
                topology_name=topo_name,
                questions=questions,
                n_agents=args.n_agents,
                n_rounds=args.n_rounds,
            )
            ds_results.append(result)

        results_by_dataset[ds_name] = ds_results

        # Consensus plot (Figure 3 style) per dataset
        trackers = [r.tracker for r in ds_results]
        plot_consensus(
            trackers,
            title=f"Consensus dynamics — {ds_name.upper()}",
            save_path=str(out_dir / f"consensus_{ds_name}.png"),
            show=False,
        )
        plot_entropy(
            trackers,
            title=f"Semantic entropy — {ds_name.upper()}",
            save_path=str(out_dir / f"entropy_{ds_name}.png"),
            show=False,
        )

    # ── Figure 2 (accuracy + tokens) ──────────────────────────────────
    if results_by_dataset:
        plot_figure2(
            results_by_dataset,
            save_path=str(out_dir / "figure2_accuracy_tokens.png"),
            show=False,
        )

    # ── Save JSON summary ──────────────────────────────────────────────
    summary = {}
    for ds_name, ds_results in results_by_dataset.items():
        summary[ds_name] = [
            {
                "topology": r.topology_name,
                "accuracy": round(r.accuracy, 4),
                "avg_tokens_per_q": round(r.avg_tokens_per_q, 1),
                "n_correct": r.n_correct,
                "n_questions": r.n_questions,
            }
            for r in ds_results
        ]

    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[done] Results saved to {out_dir}/")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()