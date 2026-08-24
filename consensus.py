"""
consensus.py — Step 5: Consensus measurement + semantic entropy.

Tracks answer agreement across agents per debate round and
computes normalized collective semantic entropy as the uncertainty signal.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

# ── shared embedder (loaded once) ─────────────────────────────────────────────
_embedder: Optional[SentenceTransformer] = None

def _get_embedder() -> SentenceTransformer:
    """
    FIX 12 (MEDIUM): the model used to load lazily on first call, which could
    stall a debate round for 10-30s the first time it was needed (surprising
    mid-experiment delay, especially on a slow laptop). It still loads lazily
    here for safety, but `evaluate.py` now calls `_get_embedder()` once up
    front (with a warm-up `.encode()` call) before any debate loop starts, so
    the cost is paid once, predictably, and download errors surface early.
    """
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


def collective_semantic_entropy(answers: list[Optional[str]], threshold: float = 0.85) -> float:
    """
    Embedding-based collective semantic entropy across agent answers.

    Steps:
      1. Embed each answer with a sentence transformer.
      2. Cluster using AgglomerativeClustering (order-independent).
      3. Compute Shannon entropy over cluster sizes and normalize to [0, 1].

    Returns a float between 0.0 (total agreement) and 1.0 (max divergence).
    """
    valid = [a for a in answers if a and a.strip()]
    total = len(valid)
    if total < 2:
        return 0.0

    embedder = _get_embedder()
    vecs = embedder.encode(valid, normalize_embeddings=True)  # L2-normalised

    # Distance is 1 - similarity. 
    distance_thresh = max(0.0, 1.0 - threshold)

    # Stable, order-independent clustering
    clusterer = AgglomerativeClustering(
        n_clusters=None,
        metric="cosine",
        linkage="average",
        distance_threshold=distance_thresh
    )
    cluster_ids = clusterer.fit_predict(vecs)

    counts = Counter(cluster_ids)
    
    # Calculate Shannon Entropy
    raw_entropy = -sum(
        (c / total) * math.log(c / total)
        for c in counts.values()
        if c > 0
    )
    
    # Normalize to [0, 1] bounds using max possible entropy: log(total)
    normalized_entropy = raw_entropy / math.log(total)
    
    return normalized_entropy

# Alias to maintain backward compatibility with evaluate.py and rewiring.py
semantic_entropy = collective_semantic_entropy


# ── stateful tracker ──────────────────────────────────────────────────────────

class ConsensusTracker:
    """
    Attach to a Debate to record metrics after every round.

    Usage:
        tracker = ConsensusTracker()
        tracker.record(round_idx, [a.last_answer for a in agents])
    """

    def __init__(self, topology_name: str = ""):
        self.topology_name = topology_name
        self.rounds: list[int] = []
        self.consensus_scores: list[float] = []
        self.entropy_scores: list[float] = []
        self.per_agent: dict[int, list[Optional[str]]] = {}

    def record(self, round_idx: int, answers: list[Optional[str]]) -> None:
        """Call once per debate round with the full agent answer list."""
        self.rounds.append(round_idx)
        self.consensus_scores.append(consensus_score(answers))
        self.entropy_scores.append(collective_semantic_entropy(answers))
        for i, ans in enumerate(answers):
            self.per_agent.setdefault(i, []).append(ans)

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
    "rewired":         {"color": "#f59e0b", "linestyle": "-",  "linewidth": 2.2, "marker": "*"}, 
}


def plot_consensus(
    trackers: list[ConsensusTracker],
    title: str = "Consensus dynamics across topologies",
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """Figure-3 style consensus trajectory plot."""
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
    """Companion entropy plot."""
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
    ax.set_ylabel("Normalized Semantic Entropy", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(framealpha=0.9, fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[entropy] Plot saved → {save_path}")
    if show:
        plt.show()

    return fig

# ── unit tests (FIX 13) ─────────────────────────────────────────────────────────
# Lightweight sanity checks so a subtle clustering/threshold bug (e.g. one that
# silently affects every question's entropy the same way) doesn't go unnoticed.
# Run directly: `python consensus.py`

if __name__ == "__main__":
    # Test 1: perfect consensus
    answers = ["A", "A", "A", "A"]
    assert consensus_score(answers) == 1.0, "Perfect consensus should be 1.0"

    # Test 2: total disagreement
    answers = ["A", "B", "C", "D"]
    score = consensus_score(answers)
    assert score == 0.25, f"Total disagreement should be 0.25, got {score}"

    # Test 3: entropy should be 0 when all answers are identical
    entropy = collective_semantic_entropy(["Paris", "Paris", "Paris"])
    assert entropy == 0.0, f"Identical answers: entropy should be 0, got {entropy}"

    # Test 4: entropy should be > 0 when answers differ semantically
    entropy = collective_semantic_entropy(["Paris", "London", "Berlin", "Tokyo"])
    assert entropy > 0.0, "Different answers should have entropy > 0"

    # Test 5: fewer than 2 valid answers -> entropy defined as 0.0 (no divergence possible)
    assert collective_semantic_entropy(["Paris"]) == 0.0
    assert collective_semantic_entropy([]) == 0.0

    print("All consensus.py tests passed.")
