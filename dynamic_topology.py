"""
dynamic_topology.py  —  LLM-Adaptive Small-World Topology  (LASW)
=================================================================

A novel adaptive topology that starts as a Watts-Strogatz small-world graph
and reshapes its edges each debate round using three signals that are unique
to LLM debate and unavailable to CNN / RNN classifiers:

  Signal A  ·  Self-reported confidence  (natural-language 0–100 scale)
      LLMs explicitly output "Confidence: 72".  CNNs produce softmax
      probabilities with very different calibration (overconfident on OOD
      inputs, underconfident after label-smoothing, etc.).  The signals are
      not interchangeable.

  Signal B  ·  Answer-flip instability  (semantic revision across rounds)
      When an LLM changes from "Paris" → "London" that is a meaningful
      epistemic event: the agent revised a belief after receiving evidence.
      A CNN's argmax flip from class-3 → class-7 may be numerical noise
      from a tiny logit shift; there is no linguistic meaning to exploit.

  Signal C  ·  Semantic isolation  (embedding distance from peer centroid)
      LLM answers are natural-language strings embeddable in semantic space.
      "Paris", "The answer is Paris, France", and "La capitale" all cluster
      together.  A CNN outputs a class index — no semantic neighbourhood
      exists.  We exploit this to detect echo chambers and outlier agents.

Three structural guarantees are enforced after every rewiring step
------------------------------------------------------------------
  (1) SW preservation
      C(G) ≥ sw_clustering_alpha × C_initial  (default α = 0.7).
      If adding a shortcut would drop clustering below this floor the edge
      is rolled back.  The WS character of the graph is never destroyed.
      Note: for k=2 WS the initial clustering is near-zero, so the effective
      guarantees for that regime are (2) and (3) below.  Use k≥4 to get a
      non-trivial clustering floor.

  (2) Minimum-degree floor
      ∀v : deg(v) ≥ min_degree  (default 2 = ring/SW baseline).
      Every agent always has at least as many connections as in the sparse
      ring — the comparison baseline stays fair.  Repair edges are added
      after pruning if any node dips below the floor.

  (3) Bridge safety
      Bridge edges (whose removal disconnects the graph) are never removed.
      Connectivity is always maintained.

Rewiring logic  (called once per debate round via `maybe_rewire()`)
-------------------------------------------------------------------
  1. Compute collective_semantic_entropy of current answers.
  2. If entropy < entropy_threshold → skip (agents already converging).
  3. Embed all answers once; reuse embeddings for all scoring below.
  4. Cluster agents by semantic similarity (AgglomerativeClustering).
  5. Score each agent for uncertainty:
       0.4 × flip_score  +  0.3 × (1 − confidence/100)  +  0.3 × isolation
  6. Pick `uncertain_id`  = argmax(uncertainty).
  7. Pick `confident_id`  = argmin(uncertainty) among agents in a DIFFERENT
     semantic cluster  (anti-echo-chamber: we want a cross-cluster bridge,
     not intra-cluster hub reinforcement).  Falls back to any other agent
     if all are in the same cluster.
  8. If the edge already exists → skip.
  9. Add shortcut.  Prune oldest safe shortcut if over budget.
 10. Enforce min-degree floor.
 11. SW preservation check; rollback on failure.
 12. Log event and return True.

Integration
-----------
  Call `topology.maybe_rewire(answers, confidences, round_idx)` from the
  debate loop immediately after agents update each round.  See debate.py.
"""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

from topology9 import BaseTopology
from consensus import collective_semantic_entropy


# ── lazy embedder (loaded once, shared across all topology instances) ──────────

_embedder: Optional[SentenceTransformer] = None


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class LLMAdaptiveTopology(BaseTopology):
    """
    LLM-Adaptive Small-World (LASW) topology.

    Starts as a Watts-Strogatz small-world graph and adaptively rewires
    each debate round using LLM-native uncertainty signals.

    Parameters
    ----------
    n_agents : int
        Number of debating agents.
    k : int
        WS initial neighbor count per side.  Default 2 matches the
        sparse ring budget (n edges total) for fair comparison.
        Use k=4 for a non-trivial clustering baseline.
    p : float
        WS rewiring probability.  0.15 is the SW sweet spot used in
        SmallWorldTopology (matches topology.py).
    seed : int
        Reproducible graph construction.
    min_degree : int
        Every node must maintain at least this many connections.
        Default 2 = ring / SW baseline.
    max_shortcuts : int
        Active adaptive shortcuts allowed at any time.  Prevents the
        graph from drifting toward a fully-connected graph.
    entropy_threshold : float
        Only rewire when collective semantic entropy exceeds this value.
        0.3 means "moderate disagreement persists".
    sw_clustering_alpha : float
        SW preservation floor: C(G) must stay ≥ alpha × C_initial.
        0.7 = allow up to 30% drop from the WS baseline.
    """

    name = "llm_adaptive_sw"

    def __init__(
        self,
        n_agents: int,
        k: int = 2,
        p: float = 0.15,
        seed: int = 42,
        min_degree: int = 2,
        max_shortcuts: int = 3,
        entropy_threshold: float = 0.3,
        sw_clustering_alpha: float = 0.7,
    ):
        self.k = k
        self.p = p
        self.min_degree = min_degree
        self.max_shortcuts = max_shortcuts
        self.entropy_threshold = entropy_threshold
        self.sw_clustering_alpha = sw_clustering_alpha

        # agent_id → rolling answer history (maxlen prevents unbounded growth)
        self._answer_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=15))

        # Active shortcuts in insertion order — oldest first for FIFO pruning
        self._shortcuts: List[Tuple[int, int]] = []

        # Full rewiring event log for post-hoc analysis and plotting
        self._rewire_log: List[Dict[str, Any]] = []

        # Recorded after _build(); used as SW preservation floor
        self._sw_clustering_baseline: float = 0.0

        super().__init__(n_agents, seed)   # calls _build()

        # Snapshot the WS graph's clustering coefficient as the preservation floor
        self._sw_clustering_baseline = nx.average_clustering(self.G)

    # ── graph construction ────────────────────────────────────────────────────

    def _build(self) -> nx.Graph:
        """Same Watts-Strogatz construction as SmallWorldTopology in topology.py."""
        return nx.watts_strogatz_graph(
            n=self.n_agents, k=self.k, p=self.p, seed=self.seed
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — called from debate.py after each round
    # ─────────────────────────────────────────────────────────────────────────

    def maybe_rewire(
        self,
        answers: List[Optional[str]],
        confidences: List[int],
        round_idx: int,
    ) -> bool:
        """
        Evaluate whether to add a shortcut this round.
        Returns True if a rewiring step was performed.

        Parameters
        ----------
        answers     : one answer string per agent (None if not yet answered)
        confidences : one self-reported confidence per agent (0–100)
        round_idx   : current debate round number (for the event log)
        """
        # ── 1. Update rolling answer history ─────────────────────────────────
        for i, ans in enumerate(answers):
            self._answer_history[i].append(ans)

        # ── 2. Check collective disagreement ─────────────────────────────────
        entropy = collective_semantic_entropy(answers)
        if entropy < self.entropy_threshold:
            return False     # agents are already converging — nothing to do

        # ── 3. Embed answers ONCE; reuse across all scoring calls below ───────
        embeddings = self._embed_answers(answers)
        clusters   = self._cluster_from_embeddings(answers, embeddings)

        # ── 4. Score every agent for uncertainty ──────────────────────────────
        scores: Dict[int, float] = {
            i: self._agent_uncertainty(i, answers, confidences, embeddings)
            for i in range(len(answers))
        }

        uncertain_id      = max(scores, key=scores.get)
        uncertain_cluster = clusters.get(uncertain_id, -1)

        # ── 5. Find most confident agent in a DIFFERENT semantic cluster ───────
        #       Cross-cluster bridge = inject a genuinely different viewpoint.
        #       Intra-cluster edge would just reinforce an existing echo chamber.
        cross_cluster = {
            i: scores[i]
            for i in range(len(answers))
            if i != uncertain_id and clusters.get(i, -1) != uncertain_cluster
        }
        # Fallback: relax cluster constraint if all agents agree semantically
        if not cross_cluster:
            cross_cluster = {
                i: scores[i] for i in range(len(answers)) if i != uncertain_id
            }

        if not cross_cluster:
            return False

        confident_id = min(cross_cluster, key=cross_cluster.get)

        # ── 6. Skip if edge already exists ────────────────────────────────────
        if self.G.has_edge(uncertain_id, confident_id):
            return False

        # ── 7. Add shortcut; prune budget; repair min-degree ──────────────────
        self._add_shortcut(uncertain_id, confident_id)
        self._prune_shortcuts_if_needed()
        self._enforce_min_degree()

        # ── 8. SW preservation check — rollback if violated ───────────────────
        if not self._sw_property_preserved():
            self._rollback_shortcut(uncertain_id, confident_id)
            self._enforce_min_degree()
            return False

        # ── 9. Log and return ─────────────────────────────────────────────────
        self._rewire_log.append({
            "round"          : round_idx,
            "entropy"        : round(entropy, 4),
            "added_edge"     : (uncertain_id, confident_id),
            "clustering"     : round(nx.average_clustering(self.G), 4),
            "n_clusters"     : len(set(clusters.values())),
            "n_shortcuts"    : len(self._shortcuts),
            "uncertainty_u"  : round(scores[uncertain_id], 3),
            "uncertainty_c"  : round(scores[confident_id], 3),
        })
        return True

    def rewire_log(self) -> List[Dict[str, Any]]:
        """Return the full rewiring event log for post-hoc analysis."""
        return self._rewire_log

    # ─────────────────────────────────────────────────────────────────────────
    # LLM-specific uncertainty scoring
    # ─────────────────────────────────────────────────────────────────────────

    def _agent_uncertainty(
        self,
        agent_id: int,
        answers: List[Optional[str]],
        confidences: List[int],
        embeddings: Dict[int, np.ndarray],
    ) -> float:
        """
        Composite uncertainty (higher = more uncertain).
        All three sub-scores exploit signals unique to LLM outputs.

          0.4 × flip_score     — how often the agent changed its answer
          0.3 × (1−conf/100)   — inverse of self-reported confidence
          0.3 × isolation      — how far the agent's answer is from peers
        """
        flip      = self._flip_score(agent_id)
        conf      = float(confidences[agent_id]) if agent_id < len(confidences) else 50.0
        conf_term = 1.0 - conf / 100.0
        isolation = self._semantic_isolation(agent_id, embeddings)
        return 0.4 * flip + 0.3 * conf_term + 0.3 * isolation

    def _flip_score(self, agent_id: int) -> float:
        """
        Fraction of consecutive round-pairs where the agent changed its answer.

        LLM-specific: exploits the fact that LLM answers are discrete,
        meaningful strings ("A", "42", "Paris") whose change is a clear
        epistemic event.  For CNNs, tracking argmax flips confuses noise
        with genuine belief revision.
        """
        history = list(self._answer_history[agent_id])
        if len(history) < 2:
            return 0.0
        flips = sum(1 for a, b in zip(history[:-1], history[1:]) if a != b)
        return flips / (len(history) - 1)

    def _semantic_isolation(
        self,
        target_id: int,
        embeddings: Dict[int, np.ndarray],
    ) -> float:
        """
        Cosine distance between the target agent's answer embedding and the
        centroid of all OTHER agents' embeddings.

        LLM-specific: requires natural-language answer strings that can be
        embedded in semantic space.  Returns 0.5 (neutral) when the target
        has no valid answer this round.

        Range: [0, 2] for unit vectors; typically [0, 1] in practice.
        """
        if target_id not in embeddings or len(embeddings) < 2:
            return 0.5   # no information → neutral uncertainty

        target_vec = embeddings[target_id]
        others     = np.stack([v for i, v in embeddings.items() if i != target_id])
        centroid   = others.mean(axis=0)
        norm       = float(np.linalg.norm(centroid))

        if norm < 1e-8:
            return 0.0   # all other agents are at origin (degenerate)

        centroid = centroid / norm
        return float(1.0 - np.dot(target_vec, centroid))   # cosine distance

    # ─────────────────────────────────────────────────────────────────────────
    # Embedding + clustering helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _embed_answers(
        self,
        answers: List[Optional[str]],
    ) -> Dict[int, np.ndarray]:
        """
        Returns {agent_id: L2-normalised embedding vector} for every agent
        with a non-empty answer this round.  Skips None / empty answers.
        """
        valid = [(i, a) for i, a in enumerate(answers) if a and a.strip()]
        if not valid:
            return {}

        embedder = _get_embedder()
        texts    = [a for _, a in valid]
        vecs     = embedder.encode(texts, normalize_embeddings=True)
        return {i: vecs[idx] for idx, (i, _) in enumerate(valid)}

    def _cluster_from_embeddings(
        self,
        answers: List[Optional[str]],
        embeddings: Dict[int, np.ndarray],
        threshold: float = 0.82,
    ) -> Dict[int, int]:
        """
        Agglomerative clustering (cosine distance, average linkage) on
        pre-computed embeddings.  Order-independent — same result regardless
        of agent numbering.

        Returns {agent_id: cluster_id}.
        Agents with no valid answer receive cluster_id = -1.
        """
        if len(embeddings) < 2:
            # All agents agree or there's only one answer; put everyone in cluster 0
            return {i: (0 if i in embeddings else -1) for i in range(len(answers))}

        agent_ids = sorted(embeddings.keys())
        vecs      = np.stack([embeddings[i] for i in agent_ids])

        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=1.0 - threshold,
        )
        labels    = clusterer.fit_predict(vecs)
        label_map = {aid: int(labels[idx]) for idx, aid in enumerate(agent_ids)}
        return {i: label_map.get(i, -1) for i in range(len(answers))}

    # ─────────────────────────────────────────────────────────────────────────
    # SW property preservation
    # ─────────────────────────────────────────────────────────────────────────

    def _sw_property_preserved(self) -> bool:
        """
        True if the graph's clustering coefficient is still at least
        sw_clustering_alpha × the Watts-Strogatz baseline captured at t=0.

        Adding shortcuts can only decrease path length (an SW improvement).
        But pruning edges can reduce clustering, which we guard against here.

        For k=2 WS the baseline clustering is near-zero (a pure ring has
        C=0 for k=2), so this check is trivially satisfied in that regime —
        the effective guarantees are bridge-safety and min-degree (see below).
        The check becomes substantive for k≥4 where the initial C is high.
        """
        if self._sw_clustering_baseline < 1e-6:
            return True   # baseline is near-zero; cannot be violated
        current = nx.average_clustering(self.G)
        return current >= self.sw_clustering_alpha * self._sw_clustering_baseline

    # ─────────────────────────────────────────────────────────────────────────
    # Shortcut management
    # ─────────────────────────────────────────────────────────────────────────

    def _add_shortcut(self, u: int, v: int) -> None:
        """Add edge and track it as an adaptive shortcut."""
        self.G.add_edge(u, v)
        self._shortcuts.append((u, v))

    def _rollback_shortcut(self, u: int, v: int) -> None:
        """
        Remove a shortcut that was just added but caused the SW preservation
        check to fail.  Always removes the edge; never leaves a dangling
        shortcut in the tracking list.
        """
        if self.G.has_edge(u, v):
            self.G.remove_edge(u, v)
        for pair in [(u, v), (v, u)]:
            if pair in self._shortcuts:
                self._shortcuts.remove(pair)
                break

    def _safe_is_bridge(self, u: int, v: int) -> bool:
        """Bridge check with a defensive fallback (assume bridge on error)."""
        if not self.G.has_edge(u, v):
            return False
        try:
            return nx.is_bridge(self.G, u, v)
        except Exception:
            return True   # conservative: treat as bridge if check fails

    def _prune_shortcuts_if_needed(self) -> None:
        """
        Remove shortcuts from the oldest end until within max_shortcuts budget.
        A shortcut is only removed if ALL three conditions hold:
          - it still exists as an edge in the graph
          - it is NOT a bridge (removal will not disconnect the graph)
          - both endpoints remain at or above min_degree after removal
        If no safe candidate is found the budget floats temporarily; we never
        disconnect the graph or violate min-degree just to meet the budget.
        """
        while len(self._shortcuts) > self.max_shortcuts:
            removed = False
            for i, (u, v) in enumerate(list(self._shortcuts)):
                if not self.G.has_edge(u, v):
                    # Stale reference (edge already removed by another step)
                    self._shortcuts.pop(i)
                    removed = True
                    break
                safe = (
                    not self._safe_is_bridge(u, v)
                    and self.G.degree(u) > self.min_degree
                    and self.G.degree(v) > self.min_degree
                )
                if safe:
                    self.G.remove_edge(u, v)
                    self._shortcuts.pop(i)
                    removed = True
                    break
            if not removed:
                # All remaining shortcuts are bridges or at the min-degree floor;
                # stop rather than violate connectivity or fairness guarantees.
                break

    # ─────────────────────────────────────────────────────────────────────────
    # Minimum-degree floor
    # ─────────────────────────────────────────────────────────────────────────

    def _enforce_min_degree(self) -> None:
        """
        If any node has degree < min_degree (can happen after a prune step),
        connect it to the nearest unconnected node by ring distance.

        "Nearest by ring distance" means we prefer local edges, preserving the
        spatial locality that is a core property of small-world graphs.  These
        are structural repair edges, NOT tracked as adaptive shortcuts.
        """
        for node in range(self.n_agents):
            while self.G.degree(node) < self.min_degree:
                candidates = [
                    n for n in range(self.n_agents)
                    if n != node and not self.G.has_edge(node, n)
                ]
                if not candidates:
                    break   # node is already connected to everyone
                # Ring distance: minimum of clockwise and counter-clockwise
                best = min(
                    candidates,
                    key=lambda n: min(
                        abs(n - node),
                        self.n_agents - abs(n - node)
                    ),
                )
                self.G.add_edge(node, best)

    # ─────────────────────────────────────────────────────────────────────────
    # Diagnostics
    # ─────────────────────────────────────────────────────────────────────────

    def stats(self) -> Dict[str, Any]:
        """Extended stats including SW health metrics."""
        base = super().stats()
        current_clustering = nx.average_clustering(self.G)
        base.update({
            "sw_clustering_baseline": round(self._sw_clustering_baseline, 3),
            "current_clustering"    : round(current_clustering, 3),
            "clustering_ratio"      : round(
                current_clustering / max(self._sw_clustering_baseline, 1e-6), 3
            ),
            "n_active_shortcuts"    : len(self._shortcuts),
            "n_rewirings_total"     : len(self._rewire_log),
            "min_degree_actual"     : (
                min(dict(self.G.degree()).values()) if self.n_agents > 0 else 0
            ),
            "is_connected"          : nx.is_connected(self.G),
        })
        return base


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import random

    print("=" * 60)
    print("LLMAdaptiveTopology smoke test")
    print("=" * 60)

    topo = LLMAdaptiveTopology(n_agents=8, k=2, p=0.15, seed=42,
                               entropy_threshold=0.1)  # low threshold → easier to trigger
    print("\nInitial stats:", topo.stats())
    print("Initial edges:", list(topo.G.edges()))

    # Simulate 4 rounds of rewiring with deliberately high-divergence mock answers
    mock_rounds = [
        (["A", "B", "A", "C", "A", "B", "D", "A"],
         [80, 40, 75, 30, 85, 55, 20, 70]),
        (["A", "C", "A", "C", "A", "B", "D", "B"],
         [82, 35, 78, 32, 87, 58, 22, 65]),
        (["A", "A", "A", "C", "A", "A", "D", "A"],
         [85, 72, 80, 28, 90, 74, 18, 79]),
        (["A", "A", "A", "A", "A", "A", "A", "A"],
         [88, 80, 83, 81, 91, 82, 75, 85]),
    ]

    for rnd, (answers, confidences) in enumerate(mock_rounds, start=1):
        rewired = topo.maybe_rewire(answers, confidences, round_idx=rnd)
        status  = "REWIRED" if rewired else "no change"
        print(f"\n[Round {rnd}] entropy evaluated → {status}")
        if rewired:
            evt = topo.rewire_log()[-1]
            print(f"  edge added  : {evt['added_edge']}")
            print(f"  entropy     : {evt['entropy']}")
            print(f"  clustering  : {evt['clustering']}")
            print(f"  n_clusters  : {evt['n_clusters']}")

    print("\nFinal stats:", topo.stats())

    # ── Verify all three guarantees ──────────────────────────────────────────
    print("\nVerifying guarantees …")

    C = nx.average_clustering(topo.G)
    assert C >= topo.sw_clustering_alpha * topo._sw_clustering_baseline or \
           topo._sw_clustering_baseline < 1e-6, \
        f"SW clustering VIOLATED: C={C:.3f} < {topo.sw_clustering_alpha}×{topo._sw_clustering_baseline:.3f}"
    print(f"  [OK] SW clustering preserved  (C={C:.3f})")

    min_deg = min(dict(topo.G.degree()).values())
    assert min_deg >= topo.min_degree, \
        f"Min-degree VIOLATED: got {min_deg}, need ≥ {topo.min_degree}"
    print(f"  [OK] Min degree = {min_deg} ≥ {topo.min_degree}")

    assert nx.is_connected(topo.G), "Graph is DISCONNECTED!"
    print("  [OK] Graph is connected")

    print("\nAll guarantees verified. ✓")