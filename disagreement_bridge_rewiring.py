"""
disagreement_bridge_rewiring.py — Novel rewiring mechanism: Disagreement-Bridge
Rewiring (DBR).

Differs from rewiring.py's UncertaintyRewirer (paper's Section 3 mechanism) on
every axis the task asked for, while satisfying two HARD constraints the
paper's mechanism does *not* enforce:

  (A) Small-world validity is checked after every proposed change and
      rejected/rolled back otherwise (see SmallWorldGuard below for why this
      is a baseline-relative test rather than the textbook ER-sigma test).
  (B) Every accepted change is a true Watts-Strogatz-style rewire: exactly one
      edge added AND one edge removed, so |E| / average degree is pinned at
      the initial static-SW value forever — never accumulates like a FIFO
      shortcut list.

WHEN to rewire   : persistent *stagnation* of the consensus trend over a
                   sliding window (not a single-round entropy threshold).
WHICH agents     : highest-scoring pair among *persistently* disagreeing
                   agents, scored on role dissimilarity + graph distance +
                   full-reasoning embedding divergence (not confidence rank).
WHAT to remove   : a stale, already-converged prior shortcut if one exists,
                   else the lowest-edge-betweenness non-bridge edge in the
                   graph (the edge contributing least to path-length
                   reduction), never a graph-articulation edge.

See the accompanying chat message for the full design rationale.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

import networkx as nx
import numpy as np

from agent import Agent
from topology import BaseTopology, RandomTopology
from consensus import ConsensusTracker, _normalise, _get_embedder

MAX_REASONING_CHARS = 1000

# Shared with debate.py / rewiring.py: distinct per-agent temperatures.
ROLE_TEMPS = [0.2, 0.35, 0.4, 0.5, 0.45, 0.3, 0.5, 0.25]


# ── small-world validity (HARD CONSTRAINT A) ────────────────────────────────

def small_world_sigma(G: nx.Graph) -> Optional[float]:
    """
    Analytic small-world coefficient sigma = (C / Cr) / (L / Lr), where Cr, Lr
    are the *expected* clustering / path length of an Erdos-Renyi random graph
    with the same n and average degree (Cr ~ <k>/n, Lr ~ ln(n)/ln(<k>)).

    This is reported as a secondary diagnostic only. It is NOT used as the
    accept/reject gate, because this project's actual SmallWorldTopology
    defaults to k=2 (matching the sparse ring's edge budget): a degree-2
    ring/small-world graph has essentially zero triangles by construction,
    so C is structurally ~0 and this classic formula degenerates to sigma~0
    even for the paper's own unmodified starting graph. Gating on it would
    reject configurations this project actually runs. See SmallWorldGuard.
    """
    n = G.number_of_nodes()
    if n < 4 or not nx.is_connected(G):
        return None
    m = G.number_of_edges()
    avg_k = 2.0 * m / n
    if avg_k <= 1.0:
        return None
    C = nx.average_clustering(G)
    L = nx.average_shortest_path_length(G)
    Cr = avg_k / n
    Lr = math.log(n) / math.log(avg_k)
    if Cr <= 0 or Lr <= 0 or L <= 0:
        return None
    return (C / Cr) / (L / Lr)


class SmallWorldGuard:
    """
    Operational small-world validity test (HARD CONSTRAINT A), defined
    *relative to the initial static WS graph's own clustering/path length*
    rather than an analytic Erdos-Renyi reference.

    Why relative-to-baseline instead of the classic sigma test: this
    codebase's SmallWorldTopology uses k=2 by default, which gives a baseline
    clustering coefficient of ~0 (degree-2 nodes essentially cannot form
    triangles — see topology.py). The textbook sigma = (C/Cr)/(L/Lr)
    degenerates to ~0 for that graph too, so gating on "sigma > 1" would
    reject essentially every configuration this project runs, including the
    *unmodified* starting graph. Instead we require the dynamic graph to
    never regress below what the initial WS graph already had:

      - stays connected (path length must be defined),
      - average path length does not grow more than `path_tolerance` above
        the initial graph's L0 (a shortcut's entire purpose is to shorten or
        maintain paths — it should never be accepted if it lengthens them),
      - average clustering does not drop more than `clustering_tolerance`
        (absolute) below the initial graph's C0. When C0 is already ~0 (the
        k=2 case), this is trivially satisfied — there is no clustering
        property to protect at k=2 — while it becomes a real, binding
        constraint for any topology configured with C0 > 0 (e.g. k=4).

    The classic analytic sigma is still computed and logged as a secondary
    diagnostic wherever it is defined, but it does not drive accept/reject.
    """

    def __init__(
        self,
        G0: nx.Graph,
        path_tolerance: float = 0.10,
        clustering_tolerance: float = 0.05,
    ):
        if not nx.is_connected(G0):
            raise ValueError("Initial WS graph must be connected to establish a baseline.")
        self.C0 = nx.average_clustering(G0)
        self.L0 = nx.average_shortest_path_length(G0)
        self.path_tolerance = path_tolerance
        self.clustering_tolerance = clustering_tolerance

    def check(self, G: nx.Graph) -> bool:
        if not nx.is_connected(G):
            return False
        L = nx.average_shortest_path_length(G)
        C = nx.average_clustering(G)
        path_ok = L <= self.L0 * (1.0 + self.path_tolerance)
        clustering_ok = C >= self.C0 - self.clustering_tolerance
        return path_ok and clustering_ok


def try_true_rewire(
    G: nx.Graph,
    add_pair: Tuple[int, int],
    remove_pair: Tuple[int, int],
    guard: SmallWorldGuard,
) -> Tuple[bool, Optional[float]]:
    """
    Attempt a degree-neutral WS-style rewire: remove `remove_pair`, add
    `add_pair`, atomically. |E| is unchanged by construction, so average
    degree cannot drift from the initial static-SW value (HARD CONSTRAINT B).

    If the resulting graph fails `guard.check` (HARD CONSTRAINT A), the
    change is rolled back in place — callers should then try the next
    candidate rather than giving up.

    Returns (accepted, sigma_diagnostic). sigma_diagnostic may be None even
    on acceptance (e.g. degenerate k=2 baseline) — that does not affect
    acceptance, which is governed solely by the guard.
    """
    u, v = add_pair
    a, b = remove_pair

    if u == v or G.has_edge(u, v):
        return False, None
    if not G.has_edge(a, b):
        return False, None
    if frozenset((u, v)) == frozenset((a, b)):
        return False, None

    G.remove_edge(a, b)
    G.add_edge(u, v)

    if not guard.check(G):
        # Roll back exactly — never leave the graph in a rejected state.
        G.remove_edge(u, v)
        G.add_edge(a, b)
        return False, None

    return True, small_world_sigma(G)


# ── rewirer class ────────────────────────────────────────────────────────────

class DisagreementBridgeRewirer:
    """
    Tracks consensus *trend* (not a single round's entropy) to decide WHEN to
    rewire, and a role/distance/reasoning composite score to decide WHICH
    persistently-disagreeing pair to bridge. Every accepted change is a
    validated, degree-neutral true rewire (see try_true_rewire).
    """

    def __init__(
        self,
        topology: BaseTopology,
        window: int = 3,
        stall_eps: float = 0.02,
        max_attempts: int = 6,
        top_k_candidates: int = 3,
        top_k_removal: int = 5,
        path_tolerance: float = 0.10,
        clustering_tolerance: float = 0.05,
        cooldown_rounds: int = 3,
        w_role: float = 0.3,
        w_distance: float = 0.3,
        w_reasoning: float = 0.4,
    ):
        self.topology = topology
        self.window = window
        self.stall_eps = stall_eps
        self.max_attempts = max_attempts
        self.top_k_candidates = top_k_candidates
        self.top_k_removal = top_k_removal
        self.cooldown_rounds = cooldown_rounds
        self.w_role = w_role
        self.w_distance = w_distance
        self.w_reasoning = w_reasoning

        # HYSTERESIS FIX: maps an edge (as a frozenset of its two endpoints) to
        # the round number it was last touched (added OR removed). Without
        # this, a single noisy agent (e.g. a parsing failure that produces
        # garbage text every other round) can make the same pair look like a
        # fresh "persistent disagreement" every time it recurs, causing the
        # rewirer to add and remove the exact same edge back and forth
        # indefinitely — burning the shortcut budget on thrash instead of on
        # a real, resolvable epistemic split. Any edge touched within the
        # last `cooldown_rounds` rounds (whether as the add or the remove
        # side of a rewire) is excluded from both add- and removal-candidate
        # pools until the cooldown expires.
        self.edge_cooldown: Dict[frozenset, int] = {}

        # Baseline captured BEFORE any mutation, per constraint 4.
        self.guard = SmallWorldGuard(
            topology.G,
            path_tolerance=path_tolerance,
            clustering_tolerance=clustering_tolerance,
        )

        self.consensus_history: List[float] = []
        self.answer_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=window))

        # Currently-active bridge edges we ourselves added (subset of topology.G.edges()).
        self.active_shortcuts: List[Tuple[int, int]] = []
        self.shortcut_age: Dict[Tuple[int, int], int] = {}
        self.all_historical_pairs: List[Tuple[int, int]] = []
        self.round_no = 0

    # ------------------------------------------------------------------
    # bookkeeping
    # ------------------------------------------------------------------
    def _record_answers(self, agents: List[Agent]) -> None:
        for a in agents:
            self.answer_history[a.agent_id].append(_normalise(a.last_answer))

    def _is_stalled(self) -> bool:
        """
        Stalled = over the last `window` rounds, consensus's average
        round-to-round change is <= stall_eps (covers both flat trajectories
        and oscillation/degradation — the exact instability pattern the paper
        shows for the Rand topology in Figure 3), and we haven't already
        fully converged.
        """
        if len(self.consensus_history) < self.window + 1:
            return False
        if self.consensus_history[-1] >= 0.999:
            return False
        recent = self.consensus_history[-(self.window + 1):]
        diffs = [recent[i + 1] - recent[i] for i in range(len(recent) - 1)]
        avg_trend = sum(diffs) / len(diffs)
        return avg_trend <= self.stall_eps

    def _in_cooldown(self, u: int, v: int) -> bool:
        last_touch = self.edge_cooldown.get(frozenset((u, v)))
        if last_touch is None:
            return False
        return (self.round_no - last_touch) < self.cooldown_rounds

    def _persistent_disagreement_pairs(self, agents: List[Agent]) -> List[Tuple[int, int]]:
        """Pairs whose normalized answers differed in *every* round of the window."""
        ids = [a.agent_id for a in agents]
        pairs = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                u, v = ids[i], ids[j]
                hu, hv = self.answer_history[u], self.answer_history[v]
                if len(hu) < self.window or len(hv) < self.window:
                    continue
                if all(hu[k] and hv[k] and hu[k] != hv[k] for k in range(self.window)):
                    pairs.append((u, v))
        return pairs

    # ------------------------------------------------------------------
    # scoring
    # ------------------------------------------------------------------
    def _score_candidates(
        self,
        candidates: List[Tuple[int, int]],
        agents_by_id: Dict[int, Agent],
        G: nx.Graph,
    ) -> List[Tuple[float, Tuple[int, int]]]:
        try:
            diam = nx.diameter(G) if nx.is_connected(G) else G.number_of_nodes()
        except Exception:
            diam = G.number_of_nodes()
        diam = max(1, diam)

        # Embed full reasoning text once per round for all involved agents.
        emb_cache: Dict[int, np.ndarray] = {}
        involved = sorted({x for pair in candidates for x in pair})
        try:
            embedder = _get_embedder()
            texts = [(agents_by_id[i].last_response or "")[:MAX_REASONING_CHARS] for i in involved]
            vecs = embedder.encode(texts, normalize_embeddings=True)
            emb_cache = dict(zip(involved, vecs))
        except Exception as e:
            print(f"  [bridge] reasoning-embedding failed: {e} — reasoning term disabled this round")

        def reasoning_dist(u: int, v: int) -> float:
            if u in emb_cache and v in emb_cache:
                cos = float(np.dot(emb_cache[u], emb_cache[v]))
                return max(0.0, 1.0 - cos)
            return 0.5  # neutral fallback if embedding failed

        scored = []
        for (u, v) in candidates:
            role_term = 1.0 if agents_by_id[u].role != agents_by_id[v].role else 0.0
            try:
                dist = nx.shortest_path_length(G, u, v)
            except nx.NetworkXNoPath:
                dist = diam
            dist_term = min(1.0, dist / diam)
            reasoning_term = reasoning_dist(u, v)

            score = (
                self.w_role * role_term
                + self.w_distance * dist_term
                + self.w_reasoning * reasoning_term
            )
            scored.append((score, (u, v)))

        scored.sort(key=lambda x: -x[0])
        return scored

    # ------------------------------------------------------------------
    # removal candidate selection
    # ------------------------------------------------------------------
    def _select_removal_candidates(
        self,
        G: nx.Graph,
        protect_pair: Tuple[int, int],
        agents_by_id: Dict[int, Agent],
    ) -> List[Tuple[int, int]]:
        protect = frozenset(protect_pair)

        # 1. Stale shortcuts: previously-added bridges whose endpoints have
        #    since converged to the same answer — they've done their job.
        stale = []
        for (u, v) in self.active_shortcuts:
            if frozenset((u, v)) == protect:
                continue
            au = _normalise(agents_by_id[u].last_answer) if u in agents_by_id else ""
            av = _normalise(agents_by_id[v].last_answer) if v in agents_by_id else ""
            if au and av and au == av:
                stale.append((u, v))
        if stale:
            stale.sort(key=lambda p: self.shortcut_age.get(p, self.shortcut_age.get((p[1], p[0]), 0)))
            return stale

        # 2. Otherwise: lowest edge-betweenness non-bridge edges (removing a
        #    bridge/articulation edge would disconnect the graph outright).
        try:
            bridge_edges = {frozenset(e) for e in nx.bridges(G)}
        except Exception:
            bridge_edges = set()

        centrality = nx.edge_betweenness_centrality(G)
        candidates = [
            e for e in G.edges()
            if frozenset(e) not in bridge_edges
            and frozenset(e) != protect
            and not self._in_cooldown(*e)
        ]
        candidates.sort(key=lambda e: centrality.get(e, centrality.get((e[1], e[0]), 0.0)))
        return candidates[: self.top_k_removal]

    # ------------------------------------------------------------------
    # main entry point — call once per debate round
    # ------------------------------------------------------------------
    def update(self, agents: List[Agent], consensus_now: float) -> Optional[Tuple[int, int]]:
        self.round_no += 1
        self._record_answers(agents)
        self.consensus_history.append(consensus_now)

        if not self._is_stalled():
            return None

        agents_by_id = {a.agent_id: a for a in agents}
        G = self.topology.G

        disagreeing = self._persistent_disagreement_pairs(agents)
        disagreeing = [
            (u, v) for (u, v) in disagreeing
            if not G.has_edge(u, v) and not self._in_cooldown(u, v)
        ]
        if not disagreeing:
            return None

        scored = self._score_candidates(disagreeing, agents_by_id, G)
        top_candidates = [pair for _, pair in scored[: self.top_k_candidates]]

        attempts = 0
        for (u, v) in top_candidates:
            removal_candidates = self._select_removal_candidates(G, protect_pair=(u, v), agents_by_id=agents_by_id)
            for (a, b) in removal_candidates:
                attempts += 1
                if attempts > self.max_attempts:
                    break

                accepted, sigma = try_true_rewire(G, (u, v), (a, b), guard=self.guard)
                if accepted:
                    for existing in ((a, b), (b, a)):
                        if existing in self.active_shortcuts:
                            self.active_shortcuts.remove(existing)
                            self.shortcut_age.pop(existing, None)
                            break
                    self.active_shortcuts.append((u, v))
                    self.shortcut_age[(u, v)] = self.round_no
                    self.all_historical_pairs.append((u, v))

                    # Start cooldown on BOTH the newly-added and newly-removed
                    # edge, so neither can be immediately reversed next round.
                    self.edge_cooldown[frozenset((u, v))] = self.round_no
                    self.edge_cooldown[frozenset((a, b))] = self.round_no

                    sigma_str = f"{sigma:.2f}" if sigma is not None else "n/a (k=2 baseline)"
                    print(
                        f"  [bridge] stalled consensus (avg Δ<={self.stall_eps}) → TRUE rewire: "
                        f"+({u},{v}) role_diff={agents_by_id[u].role != agents_by_id[v].role} "
                        f"-({a},{b}) | sigma={sigma_str} | "
                        f"L<= {self.guard.L0*(1+self.guard.path_tolerance):.2f}, "
                        f"C>= {max(0.0, self.guard.C0-self.guard.clustering_tolerance):.2f}"
                    )
                    return (u, v)
            if attempts > self.max_attempts:
                break

        # Every candidate combination failed the SW/connectivity check —
        # correctly a no-op round rather than a forced, unsafe edit.
        return None

    def report(self) -> str:
        if not self.all_historical_pairs:
            return "No bridges were ever added."
        lines = [f"Total unique bridges explored: {len(set(self.all_historical_pairs))}"]
        lines.append(f"Final active bridges ({len(self.active_shortcuts)}):")
        for u, v in self.active_shortcuts:
            lines.append(f"  Agent {u} <-> Agent {v}")
        return "\n".join(lines)


# ── debate with disagreement-bridge rewiring ────────────────────────────────

def _plurality(answers: List[Optional[str]]) -> Optional[str]:
    from collections import Counter
    normed = [_normalise(a) for a in answers if a]
    if not normed:
        return None
    return Counter(normed).most_common(1)[0][0]


@dataclass
class BridgeDebateResult:
    question: str
    topology_name: str
    n_agents: int
    n_rounds: int
    final_answer: Optional[str]
    consensus_history: List[float]
    entropy_history: List[float]
    shortcuts: List[Tuple[int, int]]
    all_explored_shortcuts: List[Tuple[int, int]]
    agent_answers: List[List[Optional[str]]]
    total_tokens_approx: int = 0

    def summary(self) -> str:
        return (
            f"Question  : {self.question}\n"
            f"Topology  : {self.topology_name} ({self.n_agents} agents, {self.n_rounds} rounds run)\n"
            f"Final ans : {self.final_answer}\n"
            f"Tokens    : ~{self.total_tokens_approx}\n"
            f"Consensus : {[round(c, 3) for c in self.consensus_history]}\n"
            f"Entropy   : {[round(e, 3) for e in self.entropy_history]}\n"
            f"Bridges   : Active={self.shortcuts} | Total Explored={len(self.all_explored_shortcuts)}"
        )


class DebateWithDisagreementBridge:
    """
    Drop-in replacement for Debate / DebateWithRewiring. Must be constructed
    with a SmallWorldTopology instance (constraint 4: start from standard WS).
    """

    def __init__(
        self,
        topology: BaseTopology,
        n_rounds: int = 14,
        window: int = 3,
        stall_eps: float = 0.02,
        path_tolerance: float = 0.10,
        clustering_tolerance: float = 0.05,
        cooldown_rounds: int = 3,
        early_stop: bool = False,
        verbose: bool = True,
        dataset_type: str = "mcq",
    ):
        self.topology = topology
        self.max_allowed_rounds = n_rounds
        self.early_stop = early_stop
        self.verbose = verbose
        self.dataset_type = dataset_type

        self.agents: List[Agent] = [
            Agent(
                agent_id=i,
                temperature=ROLE_TEMPS[i % len(ROLE_TEMPS)],
                dataset_type=dataset_type,
            )
            for i in range(topology.n_agents)
        ]
        self.rewirer = DisagreementBridgeRewirer(
            topology=topology,
            window=window,
            stall_eps=stall_eps,
            path_tolerance=path_tolerance,
            clustering_tolerance=clustering_tolerance,
            cooldown_rounds=cooldown_rounds,
        )
        self.tracker = ConsensusTracker(topology_name=topology.name + "_bridge")
        self.total_tokens = 0

    def _approximate_tokens(self, text: str) -> int:
        return len(text) // 4 if text else 0

    def run(self, question: str) -> BridgeDebateResult:
        agent_answers: List[List[Optional[str]]] = []
        self.total_tokens = self._approximate_tokens(question) * self.topology.n_agents

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Bridge-Rewired Debate | topology={self.topology.name} | agents={self.topology.n_agents}")
            print(f"Question: {question}")
            print(f"{'='*60}")
            print("\n[Round 0] Independent responses …")

        for agent in self.agents:
            agent.initial_response(question)
            self.total_tokens += self._approximate_tokens(agent.last_response)
            if self.verbose:
                print(f"  Agent {agent.agent_id} ({agent.role}) [Conf: {agent.last_confidence}]: {agent.last_answer}")

        answers_r0 = [a.last_answer for a in self.agents]
        self.tracker.record(0, answers_r0)
        agent_answers.append(answers_r0)
        self.rewirer.update(self.agents, self.tracker.consensus_scores[-1])

        actual_rounds_run = 0
        for rnd in range(1, self.max_allowed_rounds + 1):
            actual_rounds_run = rnd
            if self.verbose:
                print(f"\n[Round {rnd}] Message passing …")

            if isinstance(self.topology, RandomTopology):
                self.topology.resample()

            summaries_per_agent = []
            for agent in self.agents:
                neighbor_ids = self.topology.neighbors(agent.agent_id)
                summaries = [
                    {
                        "id": nid,
                        "answer": self.agents[nid].last_answer,
                        "confidence": getattr(self.agents[nid], "last_confidence", 50),
                        "reasoning": self.agents[nid].last_response[:MAX_REASONING_CHARS],
                    }
                    for nid in neighbor_ids
                ]
                summaries_per_agent.append(summaries)

            for agent, summaries in zip(self.agents, summaries_per_agent):
                agent.update(summaries)
                self.total_tokens += self._approximate_tokens(agent.last_response)
                if self.verbose:
                    print(f"  Agent {agent.agent_id} [Conf: {agent.last_confidence}]: {agent.last_answer}")

            answers = [a.last_answer for a in self.agents]
            self.tracker.record(rnd, answers)
            agent_answers.append(answers)

            if self.verbose:
                print(
                    f"  → Consensus: {self.tracker.consensus_scores[-1]:.3f} | "
                    f"Entropy: {self.tracker.entropy_scores[-1]:.3f}"
                )

            if (
                self.early_stop
                and rnd > 1
                and self.tracker.consensus_scores[-1] >= 1.0
                and self.tracker.consensus_scores[-2] >= 1.0
            ):
                if self.verbose:
                    print(f"\n[!] Early stopping triggered at Round {rnd}: Stable consensus reached.")
                break

            self.rewirer.update(self.agents, self.tracker.consensus_scores[-1])

        final_answer = _plurality([a.last_answer for a in self.agents])

        if self.verbose:
            print(f"\n[Done]  {final_answer}")
            print(self.rewirer.report())

        return BridgeDebateResult(
            question=question,
            topology_name=self.topology.name,
            n_agents=self.topology.n_agents,
            n_rounds=actual_rounds_run,
            final_answer=final_answer,
            consensus_history=self.tracker.consensus_scores,
            entropy_history=self.tracker.entropy_scores,
            shortcuts=self.rewirer.active_shortcuts,
            all_explored_shortcuts=self.rewirer.all_historical_pairs,
            agent_answers=agent_answers,
            total_tokens_approx=self.total_tokens,
        )


# ── structural smoke test (no LLM calls; graph mechanics only) ─────────────

if __name__ == "__main__":
    from topology import SmallWorldTopology

    # Project's actual defaults: n_agents=8, k=2 -> degenerate baseline clustering.
    topo = SmallWorldTopology(n_agents=8, k=2, p=0.15, seed=42)
    G = topo.G
    n_edges_before = G.number_of_edges()
    avg_deg_before = 2 * n_edges_before / G.number_of_nodes()
    guard = SmallWorldGuard(G)
    print(f"Initial WS graph (k=2, project defaults): edges={n_edges_before}, "
          f"avg_deg={avg_deg_before:.2f}, C0={guard.C0:.3f}, L0={guard.L0:.3f}")
    assert guard.check(G), "Guard must accept the graph's own unmodified baseline"

    import random as _random
    rng = _random.Random(0)
    accepted, rejected = 0, 0
    for _ in range(300):
        nodes = list(G.nodes())
        u, v = rng.sample(nodes, 2)
        if G.has_edge(u, v):
            continue
        existing_edges = list(G.edges())
        a, b = rng.choice(existing_edges)
        ok, sigma = try_true_rewire(G, (u, v), (a, b), guard=guard)
        if ok:
            accepted += 1
            assert G.number_of_edges() == n_edges_before, "Edge count drifted!"
            assert nx.is_connected(G), "Graph disconnected after accepted rewire!"
            assert guard.check(G), "Accepted rewire failed its own guard on re-check!"
        else:
            rejected += 1

    print(f"[k=2] Random true-rewire trials: accepted={accepted}, rejected={rejected}")
    print(f"[k=2] Final: edges={G.number_of_edges()} (unchanged from {n_edges_before})")

    # Second pass with k=4 (nonzero baseline clustering) to confirm the
    # clustering-preservation term is a real, binding constraint there.
    topo2 = SmallWorldTopology(n_agents=8, k=4, p=0.15, seed=42)
    G2 = topo2.G
    n_edges_before2 = G2.number_of_edges()
    guard2 = SmallWorldGuard(G2)
    print(f"\nInitial WS graph (k=4): edges={n_edges_before2}, "
          f"C0={guard2.C0:.3f}, L0={guard2.L0:.3f}, sigma={small_world_sigma(G2)}")
    assert guard2.C0 > 0, "k=4 baseline should have nonzero clustering"

    accepted2, rejected2 = 0, 0
    for _ in range(300):
        nodes = list(G2.nodes())
        u, v = rng.sample(nodes, 2)
        if G2.has_edge(u, v):
            continue
        existing_edges = list(G2.edges())
        a, b = rng.choice(existing_edges)
        ok, sigma = try_true_rewire(G2, (u, v), (a, b), guard=guard2)
        if ok:
            accepted2 += 1
            assert G2.number_of_edges() == n_edges_before2
            assert nx.is_connected(G2)
            assert guard2.check(G2)
        else:
            rejected2 += 1
    print(f"[k=4] Random true-rewire trials: accepted={accepted2}, rejected={rejected2}")
    print(f"[k=4] Final: edges={G2.number_of_edges()} (unchanged), "
          f"C={nx.average_clustering(G2):.3f} (>= C0-{guard2.clustering_tolerance}), "
          f"sigma={small_world_sigma(G2)}")

    print("\nAll structural invariants held for both k=2 and k=4 baselines. Smoke test passed.")
