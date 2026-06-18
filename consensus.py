"""
consensus.py — Step 5: Consensus measurement + semantic entropy.

Tracks answer agreement across agents per debate round and
computes semantic entropy as the uncertainty signal for Step 6.

Key functions:
    consensus_score()       — plurality fraction (already used in debate.py)
    semantic_entropy()      — embedding-based uncertainty across agent answers
    plot_consensus()        — Figure 3 style trajectory plot
    ConsensusTracker        — stateful tracker, attach to a Debate run
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sentence_transformers import SentenceTransformer

# ── shared embedder (loaded once) ─────────────────────────────────────────────
_embedder: Optional[SentenceTransformer] = None

def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# ── helpers ───────────────────────────────────────────────────────────────────

def _normalise(answer: Optional[str]) -> str:
    import re
    if not answer:
        return ""
    return re.sub(r"[^\w\s]", "", answer.lower()).strip()


def consensus_score(answers: list[Optional[str]]) -> float:
    """
    Fraction of agents that agree with the plurality answer.
    1.0 = full consensus, 1/n = complete disagreement.
    """
    normed = [_normalise(a) for a in answers if a]
    if not normed:
        return 0.0
    most_common = Counter(normed).most_common(1)[0][1]
    return most_common / len(normed)


def semantic_entropy(answers: list[Optional[str]]) -> float:
    """
    Embedding-based semantic entropy across agent answers.

    Steps:
      1. Embed each answer with a sentence transformer.
      2. Cluster by cosine similarity > threshold (greedy).
      3. Compute Shannon entropy over cluster sizes.

    High entropy  → agents are semantically diverse (divergent).
    Low entropy   → agents have converged to similar meanings.

    Returns a float in [0, log(n_agents)].
    """
    valid = [a for a in answers if a and a.strip()]
    if len(valid) < 2:
        return 0.0

    embedder = _get_embedder()
    vecs = embedder.encode(valid, normalize_embeddings=True)  # L2-normalised

    # Greedy cosine-similarity clustering (threshold = 0.85)
    THRESHOLD = 0.85
    cluster_ids = [-1] * len(valid)
    cluster_reps: list[np.ndarray] = []

    for i, vec in enumerate(vecs):
        assigned = False
        for cid, rep in enumerate(cluster_reps):
            if float(np.dot(vec, rep)) >= THRESHOLD:
                cluster_ids[i] = cid
                assigned = True
                break
        if not assigned:
            cluster_ids[i] = len(cluster_reps)
            cluster_reps.append(vec)

    counts = Counter(cluster_ids)
    total = len(valid)
    entropy = -sum(
        (c / total) * math.log(c / total)
        for c in counts.values()
        if c > 0
    )
    return entropy


# ── stateful tracker ──────────────────────────────────────────────────────────

class ConsensusTracker:
    """
    Attach to a Debate to record metrics after every round.

    Usage:
        tracker = ConsensusTracker()
        # after each agent.update() call:
        tracker.record(round_idx, [a.last_answer for a in agents])
    """

    def __init__(self, topology_name: str = ""):
        self.topology_name = topology_name
        self.rounds: list[int] = []
        self.consensus_scores: list[float] = []
        self.entropy_scores: list[float] = []
        # agent_id → list of per-round answers
        self.per_agent: dict[int, list[Optional[str]]] = {}

    def record(self, round_idx: int, answers: list[Optional[str]]) -> None:
        """Call once per debate round with the full agent answer list."""
        self.rounds.append(round_idx)
        self.consensus_scores.append(consensus_score(answers))
        self.entropy_scores.append(semantic_entropy(answers))
        for i, ans in enumerate(answers):
            self.per_agent.setdefault(i, []).append(ans)

    def most_uncertain_agent(self) -> int:
        """
        Return the agent_id whose answers have changed most across rounds
        (highest 'flip rate') — used by Step 6 rewiring.
        """
        flip_counts: dict[int, int] = {}
        for agent_id, history in self.per_agent.items():
            normed = [_normalise(a) for a in history]
            flips = sum(1 for i in range(1, len(normed)) if normed[i] != normed[i - 1])
            flip_counts[agent_id] = flips
        return max(flip_counts, key=flip_counts.get)

    def most_confident_agent(self) -> int:
        """
        Return the agent_id that stuck with one answer most consistently.
        """
        flip_counts: dict[int, int] = {}
        for agent_id, history in self.per_agent.items():
            normed = [_normalise(a) for a in history]
            flips = sum(1 for i in range(1, len(normed)) if normed[i] != normed[i - 1])
            flip_counts[agent_id] = flips
        return min(flip_counts, key=flip_counts.get)

    def summary(self) -> dict:
        return {
            "topology": self.topology_name,
            "rounds": self.rounds,
            "consensus": [round(c, 4) for c in self.consensus_scores],
            "entropy": [round(e, 4) for e in self.entropy_scores],
        }


# ── plotting ──────────────────────────────────────────────────────────────────

STYLE: dict[str, dict] = {
    "small_world":     {"color": "#2563eb", "linestyle": "-",  "linewidth": 2.2, "marker": "o"},
    "sparse_ring":     {"color": "#16a34a", "linestyle": "--", "linewidth": 1.8, "marker": "s"},
    "random":          {"color": "#dc2626", "linestyle": ":",  "linewidth": 1.8, "marker": "^"},
    "fully_connected": {"color": "#9333ea", "linestyle": "-.", "linewidth": 1.6, "marker": "D"},
}


def plot_consensus(
    trackers: list[ConsensusTracker],
    title: str = "Consensus dynamics across topologies",
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Figure-3 style consensus trajectory plot.

    Parameters
    ----------
    trackers  : one ConsensusTracker per topology
    save_path : if given, saves figure to this path (e.g. 'consensus.png')
    show      : if True, calls plt.show()
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for t in trackers:
        style = STYLE.get(t.topology_name, {"color": "gray", "linestyle": "-", "linewidth": 1.5, "marker": "o"})
        ax.plot(
            t.rounds,
            t.consensus_scores,
            label=t.topology_name.replace("_", " ").title(),
            **style,
            markersize=5,
            alpha=0.9,
        )
        # shaded variance band (±0 here, but hook exists for multi-seed runs)
        ax.fill_between(t.rounds, t.consensus_scores, t.consensus_scores, alpha=0.08, color=style["color"])

    ax.set_xlabel("Debate round (t)", fontsize=11)
    ax.set_ylabel("Consensus", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[consensus] Plot saved → {save_path}")
    if show:
        plt.show()

    return fig


def plot_entropy(
    trackers: list[ConsensusTracker],
    title: str = "Semantic entropy across topologies",
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """Companion entropy plot — mirrors plot_consensus() in style."""
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for t in trackers:
        style = STYLE.get(t.topology_name, {"color": "gray", "linestyle": "-", "linewidth": 1.5, "marker": "o"})
        ax.plot(
            t.rounds,
            t.entropy_scores,
            label=t.topology_name.replace("_", " ").title(),
            **style,
            markersize=5,
            alpha=0.9,
        )

    ax.set_xlabel("Debate round (t)", fontsize=11)
    ax.set_ylabel("Semantic entropy", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[entropy] Plot saved → {save_path}")
    if show:
        plt.show()

    return fig


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate two topologies with fake answer streams
    import random
    random.seed(0)

    choices = ["42", "Paris", "Berlin", "42", "London"]

    def fake_run(n_rounds=5, drift=0.3) -> ConsensusTracker:
        tracker = ConsensusTracker(topology_name="small_world")
        answer_pool = ["42"] * 6 + ["43"] * 2
        for rnd in range(n_rounds + 1):
            answers = [random.choice(answer_pool) for _ in range(8)]
            if rnd > 2:  # simulate convergence
                answers = ["42"] * 8
            tracker.record(rnd, answers)
        return tracker

    t1 = ConsensusTracker("small_world")
    t2 = ConsensusTracker("random")
    for rnd in range(6):
        t1.record(rnd, ["42"] * 5 + ["43"] * 3 if rnd < 3 else ["42"] * 8)
        t2.record(rnd, ["42", "43", "42", "44", "42", "43", "42", "43"] if rnd % 2 == 0 else ["42"] * 8)

    print(t1.summary())
    print(t2.summary())
    plot_consensus([t1, t2], show=False, save_path="consensus_test.png")
    print("Smoke test passed.")