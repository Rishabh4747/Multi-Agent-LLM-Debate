"""
evaluate.py — Step 7: Benchmarks + evaluation.

Runs the full multi-agent debate across all topologies (including
adaptive uncertainty-guided rewiring) on ARC-Challenge and GSM8K.
Produces:
  - Accuracy comparison (Figure 2 top)
  - Token cost comparison (Figure 2 bottom)
  - Consensus and Entropy trajectory plots (Figure 3 - Paper Style)
  - A results JSON file for further analysis (including rewiring stats
    and a single-agent baseline)

Fixes applied from improvements_checklist.md:
  FIX 17 (CRITICAL): default --n_questions raised 10 -> 50 (paper-comparable
                      sample size; 7-10 questions is too few to break a
                      ceiling/floor effect).
  FIX 18 (HIGH):      consensus/entropy trajectories were already averaged
                      across questions+seeds in this file (nanmean/nanstd
                      over padded histories) — kept and documented.
  FIX 19 (HIGH):      multi-seed averaging was already present (--seeds) —
                      kept; default list widened to 5 seeds per the checklist.
  FIX 20 (HIGH):      added a single-agent baseline, run once per dataset
                      before the topology loop, logged into results.json.
  FIX 21 (HIGH):      GSM8K gold-label extraction (#### <num>) was already
                      correct in load_gsm8k — kept.
  FIX 22 (HIGH):      fully_connected was already in the default topology
                      list — kept; default topology set documented explicitly.
  FIX 23 (HIGH):      default --n_rounds raised 5 -> 14 (topology differences
                      in consensus stability only become visible after round
                      8+); default --early_stop is now False so every
                      topology runs the same number of rounds and Figure-3
                      style trajectories stay aligned on the x-axis.
  FIX 24 (HIGH):      every run is now append-written to a per-topology
                      .jsonl checkpoint immediately after it completes, and
                      evaluate_topology() resumes from that file on restart
                      instead of redoing already-completed (seed, question)
                      pairs.
  FIX 25 (MEDIUM):    MCQ answers are normalised to a bare letter before
                      comparison (check_arc) — already present, kept.
  FIX 27 (MEDIUM):    a global seed is pinned at the very top of main(), in
                      addition to the existing per-run reseeding, so dataset
                      shuffling and any other incidental randomness is fully
                      reproducible run-to-run.
  FIX 29 (LOW):       avg_tokens_per_q already aggregated and printed per
                      topology — kept.
  FIX 30 (LOW):       per-question shortcut pairs (explored + final-active)
                      are now logged for the "rewired" topology.

  Note on FIX 28 (ScienceQA text-only filter): this evaluate.py only wires
  up ARC-Challenge and GSM8K loaders (no ScienceQA loader exists here), so
  FIX 28 doesn't apply to this file as written. If a ScienceQA loader is
  added later, filter to `row["image"] is None` before formatting questions.
"""

from __future__ import annotations
# Add this alongside your other debate orchestrator imports
from rewiring import DebateWithRewiring
from diversity_rewiring import DebateWithDiversityRewiring  # <-- Add this line
from orthogonal_rewiring import DebateWithOrthogonalRewiring
import argparse
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from datasets import load_dataset

from topology import (
    RingTopology,
    FullyConnectedTopology,
    RandomTopology,
    SmallWorldTopology,
)
from agent import Agent
from consensus import semantic_entropy, _get_embedder
from debate import Debate
from rewiring import DebateWithRewiring

# ── Enforce Academic Plotting Standards ──
plt.rcParams["font.family"] = "serif"

# FIX 27: global seed pinned once, up front, in addition to the existing
# per-run reseeding inside evaluate_topology(). NetworkX/random/numpy all
# read from these global generators at various points (dataset shuffling,
# topology construction defaults, etc.), so pinning here makes the whole
# pipeline reproducible end-to-end, not just the debate rounds.
GLOBAL_SEED = 42
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)


# ── answer checking ────────────────────────────────────────────────────────────

def _norm(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r"[^\w]", "", s.lower()).strip()


def check_arc(predicted: Optional[str], correct: str) -> bool:
    """ARC: Extract standalone letter to avoid false negatives (e.g. 'The answer is B')."""
    if not predicted:
        return False
    matches = re.findall(r"\b([A-Da-d])\b", predicted)
    if matches:
        return matches[-1].upper() == correct.strip().upper()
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

def load_arc(n: int = 50, seed: int = 42) -> list[dict]:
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


def load_gsm8k(n: int = 50, seed: int = 42) -> list[dict]:
    ds = load_dataset("openai/gsm8k", "main", split="test")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    items = []
    for row in ds:
        answer_match = re.search(r"####\s*([\d,]+)", row["answer"])
        answer = answer_match.group(1).replace(",", "") if answer_match else row["answer"]
        items.append({
            "question": row["question"],
            "answer": answer,
            "check": "gsm8k",
        })
    return items


# ── FIX 20: single-agent baseline ───────────────────────────────────────────────

def single_agent_baseline(
    questions: list[dict],
    dataset_type: str,
    checker,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Runs ONE agent (no debate, no topology) independently on every question.

    This is the control that justifies multi-agent overhead: if a single
    agent already scores at or near the ceiling on the chosen question
    subset, debate is adding cost without adding signal, and any topology
    comparison built on that subset is uninformative.
    """
    random.seed(seed)
    np.random.seed(seed)

    correct = 0
    total_tokens = 0
    per_question = []

    print(f"\n{'─'*65}")
    print(f"Single-agent baseline | {len(questions)} Qs | dataset_type={dataset_type}")
    print(f"{'─'*65}")

    for i, item in enumerate(questions):
        agent = Agent(agent_id=0, temperature=0.4, dataset_type=dataset_type)
        agent.initial_response(item["question"])
        is_correct = checker(agent.last_answer, item["answer"])
        correct += int(is_correct)
        tokens = len(item["question"]) // 4 + len(agent.last_response) // 4
        total_tokens += tokens
        per_question.append({
            "q_idx": i,
            "predicted": agent.last_answer,
            "correct": is_correct,
        })
        if verbose:
            status = "✓" if is_correct else "✗"
            print(f"  Q{i:03d}: {status}  pred={str(agent.last_answer)[:20]:20s}  gold={str(item['answer'])[:10]}")

    n = len(questions)
    accuracy = correct / n if n else 0.0
    avg_tokens = total_tokens / n if n else 0.0
    print(f"\n  → Single-agent baseline accuracy: {accuracy:.1%}  |  Avg tokens/Q: {avg_tokens:.0f}")

    return {
        "accuracy": round(accuracy, 4),
        "avg_tokens_per_q": round(avg_tokens, 1),
        "n_questions": n,
        "per_question": per_question,
    }


# ── single-topology evaluation ─────────────────────────────────────────────────

@dataclass
class TopologyResult:
    topology_name: str
    dataset: str
    n_questions: int
    n_seeds: int
    accuracy: float
    avg_tokens_per_q: float
    avg_rounds: float
    avg_rewires: float  # Tracks how active the proposed mechanism was
    consensus_mean: list[float]
    consensus_std: list[float]
    entropy_mean: list[float]
    entropy_std: list[float]
    per_question: list[dict] = field(default_factory=list)


def evaluate_topology(
    topology_name: str,
    questions: list[dict],
    seeds: list[int],
    n_agents: int = 8,
    n_rounds: int = 14,
    early_stop: bool = False,
    entropy_thresh: float = 0.05,
    max_shortcuts: int = 3,
    verbose: bool = False,
    output_dir: str = "results",
) -> TopologyResult:
    """
    Run the full debate on every question across multiple seeds for one
    topology.

    FIX 24: checkpointed via a per-(topology, dataset) .jsonl log under
    `<output_dir>/logs/`. Every (seed, question) run is appended immediately
    after it finishes, and on a restart, already-logged runs are skipped and
    their results re-hydrated into the aggregates — a crash loses at most
    the single in-flight run, not the whole evaluation.
    """

    if not questions:
        raise ValueError("No questions provided")

    dataset_name = questions[0].get("check", "unknown")
    checker = check_arc if dataset_name == "arc" else check_gsm8k
    dataset_type = "gsm8k" if dataset_name == "gsm8k" else "mcq"  # FIX 6 plumbing

    log_path = Path(output_dir) / "logs" / f"{dataset_name}_{topology_name}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    per_question: list[dict] = []
    all_consensus_histories: list[list[float]] = []
    all_entropy_histories: list[list[float]] = []
    total_correct = 0
    total_tokens = 0

    # FIX 24: load any previously-completed runs for this (topology, dataset).
    completed: dict[tuple[int, int], dict] = {}
    if log_path.exists():
        with open(log_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    completed[(rec["seed"], rec["q_idx"])] = rec
                except Exception:
                    continue

        for rec in completed.values():
            pq = rec["per_question"]
            per_question.append(pq)
            if "error" not in pq:
                if rec.get("consensus_history"):
                    all_consensus_histories.append(rec["consensus_history"])
                if rec.get("entropy_history"):
                    all_entropy_histories.append(rec["entropy_history"])
                total_correct += int(pq["correct"])
                total_tokens += pq.get("tokens", 0)

    total_runs = len(questions) * len(seeds)
    print(f"\n{'─'*65}")
    print(f"Topology: {topology_name:15s} | {len(questions)} Qs | {len(seeds)} Seeds ({total_runs} runs max)")
    if completed:
        print(f"  [checkpoint] Resuming from {log_path} — {len(completed)}/{total_runs} runs already logged.")
    print(f"{'─'*65}")

    run_count = 0
    for seed in seeds:
        for q_idx, item in enumerate(questions):
            run_count += 1
            key = (seed, q_idx)
            if key in completed:
                continue  # FIX 24: already logged, skip recompute

            print(f"  Run {run_count:03d}/{total_runs} (Seed {seed}): ", end="", flush=True)

            # Strict Random Seed Enforcement per run
            random.seed(seed + run_count)
            np.random.seed(seed + run_count)

            # Instantiate topology dynamically.
            # FIX 1 cascade: SmallWorldTopology now defaults to p=0.1 (true SW
            # regime) instead of the previous p=0.3 call-site override.
            def get_topology():
                if topology_name == "sparse":          return RingTopology(n_agents, seed=seed)
                if topology_name == "random":          return RandomTopology(n_agents, seed=seed)
                if topology_name == "small_world":     return SmallWorldTopology(n_agents, seed=seed)
                if topology_name == "fully_connected": return FullyConnectedTopology(n_agents, seed=seed)
                if topology_name == "orthogonal": return SmallWorldTopology(n_agents, seed=seed)
                # Fair ablation: Adaptive SW starts identical to Static SW
                if topology_name in ("rewired", "diverse_rewired"): 
                    return SmallWorldTopology(n_agents, seed=seed)
                raise ValueError(f"Unknown topology: {topology_name}")

            topo = get_topology()

            if topology_name == "diverse_rewired":
                debate = DebateWithDiversityRewiring(
                    topology=topo,
                    n_rounds=n_rounds,
                    entropy_thresh=entropy_thresh,
                    max_shortcuts=max_shortcuts,
                    verbose=verbose,
                    dataset_type=dataset_type,
                    early_stop=early_stop,
                )
            elif topology_name == "rewired":
                debate = DebateWithRewiring(
                    topology=topo,
                    n_rounds=n_rounds,
                    entropy_thresh=entropy_thresh,
                    max_shortcuts=max_shortcuts,
                    verbose=verbose,
                    dataset_type=dataset_type,
                )
            elif topology_name == "orthogonal":
                debate = DebateWithOrthogonalRewiring(
                    topology=topo,
                    n_rounds=n_rounds,
                    verbose=verbose,
                    dataset_type=dataset_type,
                    stalemate_threshold=2,
                    early_stop=early_stop
                )    
            else:
                debate = Debate(
                    topology=topo,
                    n_rounds=n_rounds,
                    verbose=verbose,
                    dataset_type=dataset_type,
                    early_stop=early_stop,
                )

            try:
                result = debate.run(item["question"])
            except Exception as e:
                print(f"ERROR: {e}")
                rec_pq = {
                    "question": item["question"][:80],
                    "seed": seed,
                    "q_idx": q_idx,
                    "correct": False,
                    "predicted": None,
                    "error": str(e),
                    "tokens": 0,
                    "rounds_run": 0,
                    "rewires": 0,
                }
                per_question.append(rec_pq)
                with open(log_path, "a") as f:
                    f.write(json.dumps({
                        "seed": seed, "q_idx": q_idx, "per_question": rec_pq,
                        "consensus_history": [], "entropy_history": [],
                    }) + "\n")
                continue

            consensus_hist = result.consensus_history
            if hasattr(result, "entropy_history"):
                entropy_hist = result.entropy_history
            else:
                entropy_hist = [semantic_entropy([a for a in rnd if a]) for rnd in result.agent_answers]

            all_consensus_histories.append(consensus_hist)
            all_entropy_histories.append(entropy_hist)

            q_tokens = getattr(result, "total_tokens_approx", 0)
            total_tokens += q_tokens

            # FIX 30: log exactly which shortcuts were explored / left active
            # for this question, so rewiring behaviour can be analysed later.
            shortcuts_added = list(getattr(result, "all_explored_shortcuts", []))
            shortcuts_active = list(getattr(result, "shortcuts", []))
            q_rewires = len(shortcuts_added)

            predicted = result.final_answer
            correct = checker(predicted, item["answer"])
            total_correct += int(correct)

            status = "✓" if correct else "✗"
            print(f"{status}  pred={str(predicted)[:20]:20s}  gold={str(item['answer'])[:10]}")

            rec_pq = {
                "question": item["question"][:80],
                "seed": seed,
                "q_idx": q_idx,
                "predicted": predicted,
                "correct": correct,
                "rounds_run": len(result.consensus_history) - 1,
                "rewires": q_rewires,
                "tokens": q_tokens,
                "shortcuts_added": shortcuts_added,
                "active_shortcuts_final": shortcuts_active,
            }
            per_question.append(rec_pq)

            # FIX 24: append-write immediately so a crash loses at most this run.
            with open(log_path, "a") as f:
                f.write(json.dumps({
                    "seed": seed,
                    "q_idx": q_idx,
                    "per_question": rec_pq,
                    "consensus_history": consensus_hist,
                    "entropy_history": entropy_hist,
                }) + "\n")

    # ── FIX 18: average trajectories across all questions + seeds ──────────────
    cons_mean, cons_std = [], []
    ent_mean, ent_std = [], []

    if all_consensus_histories:
        max_len = max(len(h) for h in all_consensus_histories)
        padded_cons = [h + [np.nan] * (max_len - len(h)) for h in all_consensus_histories]
        cons_mean = np.nanmean(padded_cons, axis=0).tolist()
        cons_std = np.nanstd(padded_cons, axis=0).tolist()

    if all_entropy_histories:
        max_len = max(len(h) for h in all_entropy_histories)
        padded_ent = [h + [np.nan] * (max_len - len(h)) for h in all_entropy_histories]
        ent_mean = np.nanmean(padded_ent, axis=0).tolist()
        ent_std = np.nanstd(padded_ent, axis=0).tolist()

    # Denominator Bug Fix: Safely isolate valid runs
    valid_runs = [q for q in per_question if "error" not in q]
    n_valid = len(valid_runs)

    accuracy = total_correct / n_valid if n_valid else 0.0
    avg_tokens = total_tokens / n_valid if n_valid else 0.0
    avg_rounds = sum(q["rounds_run"] for q in valid_runs) / n_valid if n_valid else 0.0
    avg_rewires = sum(q.get("rewires", 0) for q in valid_runs) / n_valid if n_valid else 0.0

    print(f"\n  → Accuracy: {accuracy:.1%}  |  Avg tokens/Q: {avg_tokens:.0f}  |  Avg Rounds: {avg_rounds:.1f}  |  Avg Rewires: {avg_rewires:.1f}")
    if n_valid < total_runs:
        print(f"  * Warning: {total_runs - n_valid} runs failed and were excluded from averages.")

    return TopologyResult(
        topology_name=topology_name,
        dataset=dataset_name,
        n_questions=len(questions),
        n_seeds=len(seeds),
        accuracy=accuracy,
        avg_tokens_per_q=avg_tokens,
        avg_rounds=avg_rounds,
        avg_rewires=avg_rewires,
        consensus_mean=cons_mean,
        consensus_std=cons_std,
        entropy_mean=ent_mean,
        entropy_std=ent_std,
        per_question=per_question,
    )


# ── Plotting Utilities (Paper Fidelity) ────────────────────────────────────────

TOPO_STYLE = {
    "small_world":     {"color": "#2563eb", "linestyle": "-",  "linewidth": 2.2, "marker": "o"},
    "sparse":          {"color": "#16a34a", "linestyle": "--", "linewidth": 1.8, "marker": "s"},
    "random":          {"color": "#dc2626", "linestyle": ":",  "linewidth": 1.8, "marker": "^"},
    "fully_connected": {"color": "#9333ea", "linestyle": "-.", "linewidth": 1.6, "marker": "D"},
    "rewired":         {"color": "#f59e0b", "linestyle": "-",  "linewidth": 2.4, "marker": "*"},
    "diverse_rewired": {"color": "#06b6d4", "linestyle": "-",  "linewidth": 2.4, "marker": "x"}, 
    "orthogonal":      {"color": "#d406b8", "linestyle": "-",  "linewidth": 2.4, "marker": "p"}, # <-- Add this line# <-- Add Cyan 'x' line
}

TOPO_LABELS = {
    "random":          "Rand",
    "sparse":          "Sparse",
    "small_world":     "Static SW",
    "fully_connected": "Fully-conn.",
    "rewired":         "Adaptive SW (Unc.)",
    "diverse_rewired": "Diverse Rewired SW",
    "orthogonal":      "Orthogonal SW" # <-- Add display string
}

def plot_trajectory(results: list[TopologyResult], metric="consensus", title="", ylabel="", save_path=None):
    """Plots Figure 3 style trajectories (Lines/Markers only, NO SD bands to match paper)."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    
    min_val, max_val = float('inf'), float('-inf')

    for r in results:
        topo = r.topology_name
        style = TOPO_STYLE.get(topo, {"color": "gray", "linestyle": "-", "linewidth": 1.5, "marker": "o"})
        mean_vals = np.array(getattr(r, f"{metric}_mean"))
        rounds = np.arange(len(mean_vals))

        # Track min and max for dynamic y-axis scaling
        valid_vals = mean_vals[~np.isnan(mean_vals)]
        if len(valid_vals) > 0:
            min_val = min(min_val, np.min(valid_vals))
            max_val = max(max_val, np.max(valid_vals))

        # Paper visual replica: markers, distinct lines, no fill_between
        ax.plot(rounds, mean_vals, label=TOPO_LABELS.get(topo, topo), **style, markersize=6, alpha=0.95)

    ax.set_xlabel("Debate round (t)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    
    # Dynamic Y-axis scaling with a 10% padding margin
    margin = (max_val - min_val) * 0.1 if max_val != min_val else 0.1
    ax.set_ylim(min_val - margin, max_val + margin)
    
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    
    # Move legend completely outside the plot to ensure it never covers data
    ax.legend(framealpha=0.95, fontsize=9, bbox_to_anchor=(1.05, 1), loc='upper left')
    
    ax.grid(True, linestyle="--", alpha=0.5)
    
    # tight_layout prevents the external legend from being cut off in the saved image
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[{metric}] Plot saved → {save_path}")


def plot_figure2(results_by_dataset: dict[str, list[TopologyResult]], save_path: Optional[str] = None):
    """Reproduce Figure 2: accuracy (top) + token cost (bottom) with publication aesthetics."""
    datasets = list(results_by_dataset.keys())
    topo_names = [r.topology_name for r in results_by_dataset[datasets[0]]]

    n_datasets = len(datasets)
    n_topos = len(topo_names)
    x = np.arange(n_datasets)

    # Paper exact formatting: tighter bars, explicit borders
    width = 0.6 / n_topos

    fig, (ax_acc, ax_tok) = plt.subplots(2, 1, figsize=(6.5, 5.5), sharex=True)
    
    min_tok, max_tok = float('inf'), float('-inf')

    for ti, topo in enumerate(topo_names):
        offset = (ti - n_topos / 2 + 0.5) * width
        acc_vals = [results_by_dataset[ds][ti].accuracy * 100 for ds in datasets]
        tok_vals = [results_by_dataset[ds][ti].avg_tokens_per_q / 1000 for ds in datasets]
        
        # Track min and max token counts for dynamic scaling
        min_tok = min(min_tok, min(tok_vals))
        max_tok = max(max_tok, max(tok_vals))

        color = TOPO_STYLE.get(topo, {}).get("color", "gray")
        label = TOPO_LABELS.get(topo, topo)

        # Added edgecolor and linewidth for paper fidelity
        bars_acc = ax_acc.bar(x + offset, acc_vals, width * 0.85, label=label, color=color, alpha=0.9, edgecolor='black', linewidth=1.2)
        ax_tok.bar(x + offset, tok_vals, width * 0.85, color=color, alpha=0.9, edgecolor='black', linewidth=1.2)

        for bar, val in zip(bars_acc, acc_vals):
            ax_acc.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=7)

    ax_acc.set_ylabel("Accuracy (%)", fontsize=11)
    ax_acc.set_ylim(0, 110)
    
    # Pushed accuracy legend outside as well for a cleaner look
    ax_acc.legend(fontsize=9, framealpha=0.95, bbox_to_anchor=(1.01, 1), loc='upper left')
    ax_acc.grid(axis="y", linestyle="--", alpha=0.5)
    ax_acc.set_title("Performance across topologies", fontsize=11, fontweight="bold")

    ax_tok.set_ylabel("Avg tokens / Q (k)", fontsize=11)
    
    # Dynamic Y-axis scaling for the tokens bar chart (starts at mid-value)
    tok_margin = (max_tok - min_tok) * 0.15 if max_tok != min_tok else 1.0
    ax_tok.set_ylim(max(0, min_tok - tok_margin), max_tok + tok_margin)
    
    ax_tok.set_xticks(x)
    ax_tok.set_xticklabels([d.upper() for d in datasets], fontsize=10)
    ax_tok.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[figure2] Saved → {save_path}")


# ── main entry point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multi-agent debate evaluation")
    parser.add_argument("--dataset",     choices=["arc", "gsm8k", "both"], default="arc")
    parser.add_argument("--n_agents",    type=int, default=8)
    parser.add_argument("--n_rounds",    type=int, default=14,
                         help="FIX 23: raised from 5 -> 14; topology differences in "
                              "consensus stability only emerge after round 8+.")
    parser.add_argument("--n_questions", type=int, default=50,
                         help="FIX 17: raised from 10 -> 50; too few questions can't "
                              "break an accuracy ceiling/floor effect.")
    parser.add_argument("--seeds",       nargs="+", type=int, default=[42, 43, 44, 45, 46],
                         help="FIX 19: multi-seed averaging (widened to 5 seeds by default).")
    parser.add_argument("--topologies",  nargs="+",
                         default=["sparse", "random", "small_world", "fully_connected", "rewired", "diverse_rewired", "orthogonal"],
                         help="Included topologies for baseline comparison.")
    parser.add_argument("--early_stop",  action="store_true", default=False,
                         help="FIX 10: disabled by default so every topology runs the "
                              "same number of rounds and trajectory plots stay aligned. "
                              "Pass --early_stop to re-enable for quick local testing.")
    parser.add_argument("--entropy_thresh", type=float, default=0.05,
                         help="FIX 14: rewirer entropy trigger threshold (was 0.15, "
                              "which never fired on ARC).")
    parser.add_argument("--max_shortcuts", type=int, default=3)
    parser.add_argument("--skip_baseline", action="store_true", default=False,
                         help="Skip the single-agent baseline (FIX 20) to save time/tokens.")
    parser.add_argument("--output_dir",  default="results")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    # FIX 12: pre-load sentence-BERT once, up front, instead of stalling the
    # first debate round of the first question for 10-30s.
    print("Pre-loading sentence-BERT model for semantic entropy/consensus...")
    _get_embedder().encode(["warmup"], normalize_embeddings=True)
    print("Model ready.\n")

    datasets_to_run: dict[str, list[dict]] = {}
    if args.dataset in ("arc", "both"):
        print("Loading ARC-Challenge …")
        datasets_to_run["arc"] = load_arc(args.n_questions, seed=args.seeds[0])
    if args.dataset in ("gsm8k", "both"):
        print("Loading GSM8K …")
        datasets_to_run["gsm8k"] = load_gsm8k(args.n_questions, seed=args.seeds[0])

    results_by_dataset: dict[str, list[TopologyResult]] = {}
    baselines: dict[str, dict] = {}

    for ds_name, questions in datasets_to_run.items():
        # FIX 20: single-agent baseline, once per dataset, before the topology loop.
        if not args.skip_baseline:
            dataset_type = "gsm8k" if ds_name == "gsm8k" else "mcq"
            checker = check_arc if ds_name == "arc" else check_gsm8k
            baselines[ds_name] = single_agent_baseline(
                questions, dataset_type=dataset_type, checker=checker, seed=args.seeds[0]
            )

        ds_results = []
        for topo_name in args.topologies:
            result = evaluate_topology(
                topology_name=topo_name,
                questions=questions,
                seeds=args.seeds,
                n_agents=args.n_agents,
                n_rounds=args.n_rounds,
                early_stop=args.early_stop,
                entropy_thresh=args.entropy_thresh,
                max_shortcuts=args.max_shortcuts,
                output_dir=str(out_dir),
            )
            ds_results.append(result)

        results_by_dataset[ds_name] = ds_results

        plot_trajectory(
            ds_results,
            metric="consensus",
            title=f"Consensus dynamics — {ds_name.upper()}",
            ylabel="Consensus",
            save_path=str(out_dir / f"consensus_{ds_name}.png")
        )
        plot_trajectory(
            ds_results,
            metric="entropy",
            title=f"Semantic entropy — {ds_name.upper()}",
            ylabel="Normalized Semantic Entropy",
            save_path=str(out_dir / f"entropy_{ds_name}.png")
        )

    if results_by_dataset:
        plot_figure2(
            results_by_dataset,
            save_path=str(out_dir / "figure2_accuracy_tokens.png")
        )

    # ── Save JSON summary ──────────────────────────────────────────────
    summary = {}
    for ds_name, ds_results in results_by_dataset.items():
        summary[ds_name] = {
            "single_agent_baseline": baselines.get(ds_name, {}).get("accuracy") if baselines.get(ds_name) else None,
            "single_agent_avg_tokens": baselines.get(ds_name, {}).get("avg_tokens_per_q") if baselines.get(ds_name) else None,
            "topologies": [
                {
                    "topology": r.topology_name,
                    "accuracy": round(r.accuracy, 4),
                    "avg_tokens_per_q": round(r.avg_tokens_per_q, 1),
                    "avg_rounds": round(r.avg_rounds, 1),
                    "avg_rewires": round(r.avg_rewires, 2),
                    "n_correct": int(round(r.accuracy * len(r.per_question))),
                    "n_runs": len(r.per_question),
                }
                for r in ds_results
            ],
        }

    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[done] Results saved to {out_dir}/")
    print(f"[done] Per-run checkpoints saved to {out_dir}/logs/ (resume-safe — FIX 24)")

if __name__ == "__main__":
    main()
