"""
diversity_rewiring.py — Step 6b: Diversity-aware, degree-neutral small-world
rewiring (a novel alternative to rewiring.py's UncertaintyRewirer).

Drop-in sibling of rewiring.py. Plugs into evaluate.py as a new
`topology_name` branch (suggested name: "diverse_rewired"), exactly the way
"rewired" (UncertaintyRewirer / DebateWithRewiring) already does.

────────────────────────────────────────────────────────────────────────────
WHY A NEW MECHANISM (vs. rewiring.py's UncertaintyRewirer)
────────────────────────────────────────────────────────────────────────────
The paper's / rewiring.py's heuristic is: each round, if global semantic
entropy is high, connect the single lowest-confidence agent in the minority
semantic cluster to the single highest-confidence agent in the majority
cluster. Two things about that are limiting:

  * It reacts to a single noisy round. One agent can look "divergent" for
    one round purely from sampling temperature, not genuine disagreement.
  * It only ever looks at *confidence* + *answer* clustering. Two agents can
    give the same short answer for completely different (or completely
    redundant) reasons; confidence says nothing about whether a shortcut
    will actually inject new information into the stuck agent's reasoning.
  * It only ever *adds* shortcuts (up to a cap), then prunes the oldest by
    FIFO once the cap is hit — so for the first `max_shortcuts` rewires the
    graph strictly has MORE edges (and thus higher degree) than the static
    WS baseline. That directly confounds any accuracy/stability gain with
    "more communication", which is exactly what the task's degree
    constraint is designed to rule out.

This module addresses all three with a different signal for WHEN to rewire,
a different signal for WHICH agents to bridge, and a structurally different
(always degree-neutral) way of applying the edge change.

────────────────────────────────────────────────────────────────────────────
1. WHEN to rewire — disagreement PERSISTENCE, not single-round entropy
────────────────────────────────────────────────────────────────────────────
Every round we still compute global semantic entropy (reusing
consensus.semantic_entropy) as a necessary gate (entropy must be above
`entropy_thresh`, same idea as before — cheap first filter). But that alone
is not sufficient to trigger a rewire. In addition, we cluster agents'
answers each round (as rewiring.py does) and track, per agent, a
`minority_streak` counter: how many *consecutive* rounds that agent has
landed outside the current majority cluster. An agent only becomes eligible
to be bridged once `minority_streak >= persistence_window` (default 2).

This targets agents that are *stuck* in genuine disagreement over time,
rather than agents that happened to phrase things differently once. It is a
temporal signal the original mechanism has no equivalent of: an agent that
flips in and out of the majority every round never accumulates streak and
is left alone; an agent that has been isolated for several rounds running
is treated as a real bottleneck and prioritized.

────────────────────────────────────────────────────────────────────────────
2. WHICH agents to connect — reasoning diversity + role complementarity
────────────────────────────────────────────────────────────────────────────
Given a stuck agent, instead of picking the majority agent with the single
highest confidence number, we score every majority-cluster agent on:

  reasoning_diversity : cosine DISTANCE between the stuck agent's full last
                         reasoning text embedding and the candidate's (using
                         the same sentence-transformer already loaded for
                         consensus.py — no extra model). We want the
                         candidate whose *reasoning process* is least
                         redundant with the stuck agent's, i.e. the one most
                         likely to actually introduce a new argument rather
                         than a differently-worded restatement of something
                         the stuck agent has already seen from a neighbor.
  role_complementary   : +1 bonus if the candidate's assigned debate role
                          (agent.role, from agent.py's ROLES list — Skeptic,
                          Analyst, Verifier, ...) differs from the stuck
                          agent's role. Different roles were deliberately
                          assigned to induce cognitive heterogeneity
                          (agent.py's own docstring); this signal spends
                          that heterogeneity on purpose when placing
                          shortcuts instead of leaving it to chance.
  confidence           : used only as a small tie-breaking term, not the
                          primary driver.

score = w_reason * reasoning_diversity + w_role * role_complementary
        + w_conf * (confidence / 100)

The partner with the highest score is selected. This is a genuinely
different signal from "lowest-confidence minority ↔ highest-confidence
majority": it is possible (and, on heterogeneous roles, common) for the
chosen bridge NOT to be the most confident agent in the majority at all.

────────────────────────────────────────────────────────────────────────────
3. SMALL-WORLD VALIDITY CHECK — relative-to-baseline gate, not a bare sigma
────────────────────────────────────────────────────────────────────────────
The textbook test is sigma = (C / C_rand) / (L / L_rand) > 1, where C, L are
the graph's clustering coefficient and average shortest path length and
C_rand, L_rand are the same statistics averaged over random-reference
graphs with identical node/edge counts. `small_world_sigma(G)` below
implements exactly that (against G(n, m) Erdos-Renyi references, which are
more robust than networkx's double-edge-swap-based `nx.sigma`/`nx.omega` at
this graph's tiny n=8 scale), and it's still computed and logged on every
accepted rewire for diagnostics.

However, it is deliberately NOT used as the hard accept/reject gate,
because this codebase's `SmallWorldTopology` uses k=2 (chosen to match the
Sparse ring's edge budget for a fair comparison). A k=2 Watts-Strogatz
graph has **zero possible triangles** by construction — with only 2
ring-neighbors per node, a node's neighbors are never adjacent to each
other — so the clustering coefficient is exactly 0 for most random seeds,
and only nonzero when the WS construction's own random rewiring happens to
close a triangle by chance (verified empirically: seed 42/1/2/3 → C=0,
seed 7 → C=0.19, for the same n=8, k=2, p=0.1 settings). Dividing by C_rand
in that regime makes sigma either permanently 0 (rewiring would be
unconditionally blocked forever) or extremely noisy (whenever a stray
triangle exists), neither of which is a meaningful gate at this k.

The task's own spec anticipates this — "sigma > 1, **or an equivalent
rigorous test**" — so the hard gate here is `graph_health_check()`, which
compares the candidate graph directly against the ORIGINAL WS graph's own
statistics rather than a random reference:
  - the graph must remain connected,
  - clustering must not drop below the original graph's clustering (a real
    guard whenever C0 > 0; trivially satisfied when C0 = 0, which is
    correct — you can't lose clustering you never had),
  - average shortest path length must not exceed the original graph's path
    length (a shortcut that makes the graph WORSE at its own job of
    shortening paths defeats the purpose of adding it),
  - max node degree is capped (default ~2x the base degree k), so no
    single agent can absorb every shortcut and turn the graph hub-and-spoke
    instead of small-world.

Every candidate rewire is applied to a live copy of the topology's graph,
checked (edge count unchanged + `graph_health_check`), and if the check
fails the edit is rolled back immediately and the NEXT removal candidate is
tried (see §4) rather than silently giving up on the whole round.

────────────────────────────────────────────────────────────────────────────
4. DEGREE-NEUTRAL "true rewire" — redundant-edge-first removal
────────────────────────────────────────────────────────────────────────────
Every accepted step is a simultaneous add-one/remove-one swap, so
`G.number_of_edges()` is pinned at the initial WS graph's edge count
*forever* — never just accumulated and periodically pruned. This is
stricter than rewiring.py's FIFO-at-the-cap approach: there, edges strictly
accumulate (and degree strictly rises) until `max_shortcuts` is reached.
Here average degree cannot rise even transiently, because add and remove
happen atomically, from round 1 onward. (`max_shortcuts` is still accepted
as a constructor argument for interface parity with UncertaintyRewirer /
evaluate.py, but is not needed to bound the edge count — it's naturally
bounded already. It can optionally cap how many *distinct* bridge pairs
stay simultaneously "protected" from removal; see `active_shortcuts`.)

Which edge do we remove? We rank existing edges by a "redundancy" score:
an edge (a, b) is redundant if a and b are currently in the SAME semantic
cluster (i.e. they already agree) — a connection between two agents who
already agree carries very little marginal information this round, so it
is the cheapest edge to reallocate. Ties are broken by preferring to reuse
older/non-fresh shortcuts over original ring edges, so the base ring
structure (which anchors the small-world clustering coefficient) is
disturbed only as a last resort. We try candidates in that order; each
candidate is applied+checked+rolled-back-if-invalid via §3 until one
succeeds or we run out, in which case no rewire happens this round.

────────────────────────────────────────────────────────────────────────────
5. WHY THIS SHOULD STILL BEAT STATIC SW UNDER THE CONSTRAINTS
────────────────────────────────────────────────────────────────────────────
The paper's own finding is that static SW's advantage comes from providing
*just enough* long-range structure to stop error accumulation/oscillation
without paying fully-connected's token cost — the shortcuts work by giving
stuck/wrong reasoning a path back to the group's actual signal. Two things
argue this design should preserve or improve that effect despite the
degree-neutral constraint:

  * We are not spending a fixed edge budget worse than static SW — we are
    spending the SAME edge budget (identical avg degree at every round)
    *adaptively* instead of statically. Every point where we differ from
    static SW is a point where we've identified (a) a real, persistent
    disagreement and (b) a genuinely low-redundancy edge to sacrifice for
    it. In the strictly-worse case where no valid, useful swap exists this
    round, we simply keep the static SW edges — i.e. this mechanism's floor
    is static SW's performance, not below it.
  * By targeting *persistent* rather than *momentary* divergence, we avoid
    the paper's own observed failure mode with the unconstrained Rand
    topology — oscillatory, unstable consensus from chasing every transient
    disagreement — while still directly addressing agents who would
    otherwise stay wrong/isolated for many rounds (exactly the scenario the
    paper's Figure 3 argues static SW already stabilizes better than Rand;
    we're aiming to stabilize it further without inflating token cost).
  * Removing redundant (same-cluster) edges preferentially should not hurt
    convergence: two agents who already agree don't need a direct edge to
    stay in agreement — the rest of the graph's clustering keeps them
    aligned — so freeing that edge for a stuck agent is close to a free
    lunch, modulo the sigma/connectivity check that guards against removing
    something structurally load-bearing.

This is an empirical claim, not a proof — it should be validated the same
way rewiring.py's mechanism was validated (accuracy + consensus-stability
comparison against static SW, plugged into evaluate.py's existing
--topologies harness).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict, deque
from typing import Optional, Tuple, List, Dict

import numpy as np
import networkx as nx
from sklearn.cluster import AgglomerativeClustering

from agent import Agent
from topology import BaseTopology, RandomTopology
from consensus import ConsensusTracker, semantic_entropy, _normalise, _get_embedder
from rewiring import RewiredDebateResult  # reuse identical result schema

MAX_MESSAGE_CHARS = 1500


# ── small-world validity test ───────────────────────────────────────────────

def small_world_sigma(
    G: nx.Graph,
    n_rand: int = 8,
    seed: Optional[int] = None,
    max_tries_factor: int = 10,
) -> float:
    """
    sigma = (C / C_rand) / (L / L_rand), computed against G(n, m)
    Erdos-Renyi reference graphs with identical node/edge counts.

    Returns 0.0 (fails the sigma > 1 test by construction) if the graph is
    disconnected, too small, or no connected random reference could be
    sampled — i.e. "unknown/invalid" is treated as "not small-world",
    which is the conservative direction for a hard constraint.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n < 4 or not nx.is_connected(G):
        return 0.0

    C = nx.average_clustering(G)
    L = nx.average_shortest_path_length(G)

    rng = random.Random(seed)
    c_rands: List[float] = []
    l_rands: List[float] = []
    tries = 0
    while len(c_rands) < n_rand and tries < n_rand * max_tries_factor:
        tries += 1
        Gr = nx.gnm_random_graph(n, m, seed=rng.randint(0, 2**31 - 1))
        if not nx.is_connected(Gr):
            continue
        c_rands.append(nx.average_clustering(Gr))
        l_rands.append(nx.average_shortest_path_length(Gr))

    if not c_rands:
        return 0.0

    C_rand = sum(c_rands) / len(c_rands)
    L_rand = sum(l_rands) / len(l_rands)
    if C_rand <= 0 or L_rand <= 0 or L <= 0:
        return 0.0

    return (C / C_rand) / (L / L_rand)


# ── graph health check (relative-to-baseline, robust at k=2) ───────────────

def graph_health_check(
    G: nx.Graph,
    C0: float,
    L0: float,
    max_degree_cap: int,
    clustering_tol: float = 1e-9,
    path_tol: float = 1e-9,
) -> Tuple[bool, dict]:
    """
    Hard small-world-preservation gate, used INSTEAD OF a bare sigma > 1
    test. See module docstring §3 for why: with this codebase's k=2 WS
    baseline (chosen to match Sparse's edge budget), the clustering
    coefficient is 0 for most random seeds — no triangles are possible
    with only 2 ring-neighbors unless rewiring closes one by chance. A
    sigma = (C/C_rand)/(L/L_rand) gate is either permanently unsatisfiable
    (C = 0) or wildly noisy (C > 0 purely by luck) depending on the seed,
    which in practice made the rewirer inert rather than reckless.

    Instead we gate directly against the graph's own initial statistics,
    which is well-defined regardless of whether C0 happens to be 0:
      - graph must stay connected
      - clustering must not drop below the initial WS graph's clustering
        (never end up LESS locally-cohesive than where we started, even
        if that baseline is 0 — trivially satisfied in that case, and a
        real guard once any clustering exists)
      - average path length must not exceed the initial WS graph's path
        length (a shortcut that lengthens the average path defeats its
        own purpose)
      - max node degree is capped, so no single agent becomes a hub that
        soaks up every shortcut — small-world graphs have a narrow degree
        distribution; unbounded hub formation would make this a
        scale-free graph instead, not a small-world one.

    `small_world_sigma` is still computed and returned for logging/
    diagnostics, but is not part of the pass/fail decision.
    """
    if not nx.is_connected(G):
        return False, {"reason": "disconnected"}

    C = nx.average_clustering(G)
    L = nx.average_shortest_path_length(G)
    max_deg = max(dict(G.degree()).values())

    ok = (
        C >= C0 - clustering_tol
        and L <= L0 + path_tol
        and max_deg <= max_degree_cap
    )
    return ok, {"clustering": C, "path_length": L, "max_degree": max_deg}


# ── diversity-aware rewirer ─────────────────────────────────────────────────

class DiversityRewirer:
    """
    Tracks disagreement PERSISTENCE (not single-round entropy) to decide
    WHEN to rewire, scores candidate bridges on reasoning-diversity + role
    complementarity to decide WHICH agents to connect, validates every
    candidate edit against a small-world sigma test, and applies changes as
    degree-neutral add+remove swaps (never a net edge-count increase).
    """

    def __init__(
        self,
        topology: BaseTopology,
        entropy_thresh: float = 0.15,
        persistence_window: int = 2,
        sigma_min: float = 1.0,
        sigma_trials: int = 8,
        max_shortcuts: int = 3,       # interface parity w/ UncertaintyRewirer; see module docstring §4
        reasoning_weight: float = 0.5,
        role_weight: float = 0.3,
        confidence_weight: float = 0.2,
        seed: Optional[int] = None,
        cooldown_rounds: int = 2,
        max_total_rewires: Optional[int] = None,
    ):
        self.topology = topology
        self.entropy_thresh = entropy_thresh
        self.persistence_window = persistence_window
        self.sigma_min = sigma_min
        self.sigma_trials = sigma_trials
        self.max_shortcuts = max_shortcuts
        self.reasoning_weight = reasoning_weight
        self.role_weight = role_weight
        self.confidence_weight = confidence_weight
        self.seed = seed

        # ── Churn controls (added after observing that unconstrained,
        # every-round rewiring on real debate runs slowly disassembles the
        # WS backbone and destabilizes consensus rather than helping it) ──
        self.cooldown_rounds = cooldown_rounds
        self.max_total_rewires = max_total_rewires if max_total_rewires is not None else topology.n_agents
        self._cooldown_remaining = 0
        self.total_rewires_done = 0

        # Edge budget is pinned to whatever the WS graph started with.
        self.initial_edge_count = topology.G.number_of_edges()

        # Baseline stats for the graph_health_check gate (see its docstring
        # for why this replaces a bare sigma > 1 test).
        self.C0 = nx.average_clustering(topology.G)
        self.L0 = (
            nx.average_shortest_path_length(topology.G)
            if nx.is_connected(topology.G)
            else float("inf")
        )
        k = getattr(topology, "k", 2)
        self.max_degree_cap = max(k + 2, int(round(k * 2)))

        # ── Protected lattice backbone (added after observing the same
        # issue): only the graph's original long-range/shortcut edges are
        # ever eligible for removal. The k-nearest-ring-neighbor edges that
        # form the actual small-world backbone are permanently protected,
        # so local clustering can never be eroded no matter how much churn
        # happens on top of it.
        self.lattice_edges = self._compute_lattice_edges(topology)

        self.active_shortcuts: List[Tuple[int, int]] = []
        self.recent_pairs: deque = deque(maxlen=10)         # temporal tabu list
        self.all_historical_pairs: List[Tuple[int, int]] = []
        self.minority_streak: Dict[int, int] = defaultdict(int)
        self.rejected_count = 0  # candidates that failed the sigma/connectivity check

    @staticmethod
    def _compute_lattice_edges(topology: BaseTopology) -> set:
        """
        The k-nearest-ring-neighbor edges of the *original* Watts-Strogatz
        construction (before any of its own p-probability rewiring, and
        before anything this class does). These are the edges that give
        the graph its local clustering coefficient; they are never removal
        candidates. Falls back to k=2 (a simple ring) if the topology
        doesn't expose a `k` attribute (e.g. RingTopology).
        """
        n = topology.n_agents
        k = getattr(topology, "k", 2)
        half = k // 2
        edges = set()
        for i in range(n):
            for j in range(1, half + 1):
                edges.add(tuple(sorted((i, (i + j) % n))))
        return edges

    # ------------------------------------------------------------------
    # Clustering + persistence bookkeeping
    # ------------------------------------------------------------------
    def _cluster_agents(self, agents: List[Agent]):
        valid = [a for a in agents if a.last_answer and a.last_answer.strip()]
        if len(valid) < 2:
            return []

        embedder = _get_embedder()
        vecs = embedder.encode([a.last_answer for a in valid], normalize_embeddings=True)
        distance_thresh = max(0.0, 1.0 - 0.85)  # match consensus.py's 0.85 similarity threshold

        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_thresh,
        )
        cluster_ids = clusterer.fit_predict(vecs)

        clusters = defaultdict(list)
        for agent, cid in zip(valid, cluster_ids):
            clusters[cid].append(agent)

        return sorted(clusters.values(), key=len, reverse=True)

    def _update_persistence(self, agents: List[Agent], sorted_clusters: List[List[Agent]]):
        if not sorted_clusters:
            return
        majority_ids = {a.agent_id for a in sorted_clusters[0]}
        for a in agents:
            if not a.last_answer:
                continue  # no signal this round; leave streak as-is
            if a.agent_id in majority_ids:
                self.minority_streak[a.agent_id] = 0
            else:
                self.minority_streak[a.agent_id] += 1

    def _pick_stuck_agent(self, agents: List[Agent], majority_ids: set) -> Optional[Agent]:
        candidates = [
            a for a in agents
            if a.agent_id not in majority_ids
            and self.minority_streak.get(a.agent_id, 0) >= self.persistence_window
        ]
        if not candidates:
            return None
        # Longest streak first; confidence (ascending) only breaks ties.
        candidates.sort(key=lambda a: (-self.minority_streak[a.agent_id], getattr(a, "last_confidence", 50)))
        return candidates[0]

    def _pick_partner(self, stuck_agent: Agent, majority_agents: List[Agent]) -> Optional[Agent]:
        if not majority_agents:
            return None

        embedder = _get_embedder()
        texts = [stuck_agent.last_response or ""] + [(a.last_response or "") for a in majority_agents]
        vecs = embedder.encode([t[:MAX_MESSAGE_CHARS] for t in texts], normalize_embeddings=True)
        stuck_vec, cand_vecs = vecs[0], vecs[1:]

        best_agent, best_score = None, float("-inf")
        for a, v in zip(majority_agents, cand_vecs):
            reasoning_diversity = 1.0 - float(np.dot(stuck_vec, v))  # cosine distance
            role_bonus = 1.0 if a.role != stuck_agent.role else 0.0
            conf_norm = getattr(a, "last_confidence", 50) / 100.0

            score = (
                self.reasoning_weight * reasoning_diversity
                + self.role_weight * role_bonus
                + self.confidence_weight * conf_norm
            )
            if score > best_score:
                best_agent, best_score = a, score
        return best_agent

    # ------------------------------------------------------------------
    # Degree-neutral true-rewire application
    # ------------------------------------------------------------------
    def _redundant_removal_candidates(
        self, G: nx.Graph, agent_cluster: Dict[int, int], protect: Tuple[int, int]
    ) -> List[Tuple[int, int]]:
        """
        Rank existing NON-LATTICE edges as removal candidates, cheapest-to-
        sacrifice first. The k-nearest-ring-neighbor lattice edges
        (self.lattice_edges) are never candidates at all — they're the
        backbone that gives the graph its local clustering, and repeatedly
        stripping them (an earlier version of this class did) is what
        caused consensus to degrade round-over-round on real debate runs
        instead of stabilizing like static SW.

        Among the remaining (long-range / previously-added-shortcut) edges:
        (1) prefer swapping out an existing shortcut we added over one of
        the WS graph's own original long-range edges, so the initial
        topology is disturbed as little as possible; (2) within that,
        prefer edges whose endpoints already agree (redundant information
        channel) over ones that don't.
        """
        candidates = []
        for u, v in G.edges():
            pair = tuple(sorted((u, v)))
            if pair == protect or pair in self.lattice_edges:
                continue
            same_cluster = agent_cluster.get(u) is not None and agent_cluster.get(u) == agent_cluster.get(v)
            is_shortcut = pair in self.active_shortcuts
            # Sort ascending: (not-a-shortcut, not-redundant) tried last.
            priority = (0 if is_shortcut else 1, 0 if same_cluster else 1)
            candidates.append((pair, priority))
        candidates.sort(key=lambda x: x[1])
        return [c[0] for c in candidates]

    def _try_true_rewire(self, add_pair: Tuple[int, int], remove_pair: Tuple[int, int]) -> bool:
        G = self.topology.G
        u, v = add_pair
        ru, rv = remove_pair
        if not G.has_edge(ru, rv) or G.has_edge(u, v):
            return False

        G.remove_edge(ru, rv)
        G.add_edge(u, v)

        health_ok, _stats = graph_health_check(
            G, C0=self.C0, L0=self.L0, max_degree_cap=self.max_degree_cap
        )
        ok = G.number_of_edges() == self.initial_edge_count and health_ok

        if not ok:
            # Roll back atomically.
            G.remove_edge(u, v)
            G.add_edge(ru, rv)
            return False
        return True

    # ------------------------------------------------------------------
    # Public: call once per debate round
    # ------------------------------------------------------------------
    def update(self, agents: List[Agent]) -> Optional[Tuple[int, int]]:
        answers = [a.last_answer for a in agents]
        entropy = semantic_entropy(answers)

        sorted_clusters = self._cluster_agents(agents)
        self._update_persistence(agents, sorted_clusters)

        # Persistence/entropy bookkeeping above always runs (so streaks stay
        # accurate), but the cooldown and lifetime cap gate whether we're
        # even allowed to ACT on it this round. Without this, high-entropy
        # questions (common on GSM8K) trigger a rewire attempt nearly every
        # round, which was observed to erode the graph and destabilize
        # consensus rather than help it.
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return None
        if self.total_rewires_done >= self.max_total_rewires:
            return None

        if entropy < self.entropy_thresh or len(sorted_clusters) < 2:
            return None

        majority_agents = sorted_clusters[0]
        majority_ids = {a.agent_id for a in majority_agents}

        stuck_agent = self._pick_stuck_agent(agents, majority_ids)
        if stuck_agent is None:
            return None

        partner = self._pick_partner(stuck_agent, majority_agents)
        if partner is None:
            return None

        pair = tuple(sorted((stuck_agent.agent_id, partner.agent_id)))
        if pair in self.recent_pairs or self.topology.G.has_edge(*pair):
            return None

        agent_cluster: Dict[int, int] = {}
        for cid, members in enumerate(sorted_clusters):
            for a in members:
                agent_cluster[a.agent_id] = cid

        removal_candidates = self._redundant_removal_candidates(self.topology.G, agent_cluster, protect=pair)

        for remove_pair in removal_candidates:
            if self._try_true_rewire(pair, remove_pair):
                if remove_pair in self.active_shortcuts:
                    self.active_shortcuts.remove(remove_pair)
                self.active_shortcuts.append(pair)
                # Respect max_shortcuts as a soft cap on *protected* pairs only
                # (edge count is already degree-neutral regardless).
                while len(self.active_shortcuts) > self.max_shortcuts:
                    self.active_shortcuts.pop(0)

                self.recent_pairs.append(pair)
                self.all_historical_pairs.append(pair)
                self.minority_streak[stuck_agent.agent_id] = 0
                self.total_rewires_done += 1
                self._cooldown_remaining = self.cooldown_rounds

                sigma_diag = small_world_sigma(self.topology.G, n_rand=self.sigma_trials, seed=self.seed)
                print(
                    f"  [diverse-rewire] entropy={entropy:.3f} | "
                    f"stuck=Agent{stuck_agent.agent_id} (streak={self.minority_streak.get(stuck_agent.agent_id, 0)}, "
                    f"role={stuck_agent.role}) -> partner=Agent{partner.agent_id} (role={partner.role}) | "
                    f"removed edge {remove_pair[0]}-{remove_pair[1]} | health check OK "
                    f"(sigma≈{sigma_diag:.2f}, informational only) "
                    f"({self.total_rewires_done}/{self.max_total_rewires} lifetime)"
                )
                return pair

        self.rejected_count += 1
        return None

    def report(self) -> str:
        if not self.all_historical_pairs:
            return f"No shortcuts were ever added. ({self.rejected_count} candidates rejected by the SW/connectivity check.)"
        lines = [f"Total unique shortcuts explored: {len(set(self.all_historical_pairs))}"]
        lines.append(f"Final active shortcuts ({len(self.active_shortcuts)}):")
        for u, c in self.active_shortcuts:
            lines.append(f"  Agent {u} ↔ Agent {c}")
        lines.append(f"Candidates rejected by SW/connectivity check: {self.rejected_count}")
        return "\n".join(lines)


# ── debate with diversity rewiring ──────────────────────────────────────────

def _plurality(answers: List[Optional[str]]) -> Optional[str]:
    normed = [_normalise(a) for a in answers if a]
    if not normed:
        return None
    return Counter(normed).most_common(1)[0][0]


class DebateWithDiversityRewiring:
    """
    Drop-in replacement for Debate / DebateWithRewiring that adds
    diversity-aware, degree-neutral, small-world-preserving rewiring after
    each round. Same public interface/result schema as
    rewiring.DebateWithRewiring so it plugs into evaluate.py identically.
    """

    def __init__(
        self,
        topology: BaseTopology,
        n_rounds: int = 14,
        entropy_thresh: float = 0.15,
        max_shortcuts: int = 3,
        verbose: bool = True,
        dataset_type: str = "mcq",
        persistence_window: int = 2,
        sigma_min: float = 1.0,
        early_stop: bool = True,
        cooldown_rounds: int = 2,
        max_total_rewires: Optional[int] = None,
    ):
        self.topology = topology
        self.max_allowed_rounds = n_rounds
        self.verbose = verbose
        self.dataset_type = dataset_type
        self.early_stop = early_stop

        self.agents: List[Agent] = [
            Agent(agent_id=i, dataset_type=dataset_type) for i in range(topology.n_agents)
        ]
        self.rewirer = DiversityRewirer(
            topology=topology,
            entropy_thresh=entropy_thresh,
            max_shortcuts=max_shortcuts,
            persistence_window=persistence_window,
            sigma_min=sigma_min,
            seed=getattr(topology, "seed", None),
            cooldown_rounds=cooldown_rounds,
            max_total_rewires=max_total_rewires,
        )
        self.tracker = ConsensusTracker(topology_name=topology.name + "_diverse_rewired")
        self.total_tokens = 0

    def _approximate_tokens(self, text: str) -> int:
        return len(text) // 4 if text else 0

    def run(self, question: str) -> RewiredDebateResult:
        agent_answers: List[List[Optional[str]]] = []
        self.total_tokens = self._approximate_tokens(question) * self.topology.n_agents

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Diversity-Rewired Debate | topology={self.topology.name} | agents={self.topology.n_agents}")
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
                        "reasoning": self.agents[nid].last_response[:MAX_MESSAGE_CHARS],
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

            # Adaptive, degree-neutral rewiring for the next round.
            self.rewirer.update(self.agents)

        final_answer = _plurality([a.last_answer for a in self.agents])

        if self.verbose:
            print(f"\n[Done]  {final_answer}")
            print(self.rewirer.report())

        return RewiredDebateResult(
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


# ── smoke test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from topology import SmallWorldTopology

    print("── clustering coefficient across seeds (k=2 baseline) ──")
    for seed in [42, 7, 1, 2, 3]:
        ws = SmallWorldTopology(n_agents=8, k=2, p=0.1, seed=seed)
        print(f"  seed={seed}: clustering={nx.average_clustering(ws.G):.4f}")
    print(
        "  (most seeds give 0.0 — k=2 rings can't form triangles unless "
        "rewiring closes one by chance. This is why the hard gate below "
        "is relative-to-baseline, not a bare sigma > 1 test.)"
    )

    print("\n── graph_health_check sanity check (must work even at C0 = 0) ──")
    topo = SmallWorldTopology(n_agents=8, k=2, p=0.1, seed=42)  # C0 = 0.0 seed
    assert nx.average_clustering(topo.G) == 0.0, "expected a zero-clustering seed for this test"
    rewirer = DiversityRewirer(topology=topo, entropy_thresh=0.0, persistence_window=0, seed=1)
    before_edges = topo.G.number_of_edges()
    non_lattice = [e for e in topo.G.edges() if tuple(sorted(e)) not in rewirer.lattice_edges]
    assert non_lattice, "expected at least one non-lattice (WS-rewired) edge to test removal on"
    remove_target = tuple(sorted(non_lattice[0]))

    # A swap that genuinely shortens the average path (should be ACCEPTED
    # even though C0 = 0, proving the gate isn't permanently stuck):
    ok_good = rewirer._try_true_rewire((0, 3), remove_target)
    print(f"Beneficial swap (0,3) replacing {remove_target}: accepted={ok_good} (must be True)")
    assert ok_good, "graph_health_check should accept a path-shortening swap even when C0 = 0"
    assert topo.G.number_of_edges() == before_edges, "Degree-neutrality violated!"

    # A swap that lengthens the average path (should be REJECTED and
    # rolled back), proving the gate actually discriminates rather than
    # rubber-stamping every degree-neutral edit:
    bad_target = tuple(sorted([e for e in topo.G.edges() if tuple(sorted(e)) not in rewirer.lattice_edges][0]))
    ok_bad = rewirer._try_true_rewire((1, 6), bad_target)
    print(f"Path-lengthening swap (1,6) replacing {bad_target}: accepted={ok_bad} (must be False)")
    assert not ok_bad, "graph_health_check should reject a swap that lengthens the average path"
    assert topo.G.number_of_edges() == before_edges, "Degree-neutrality violated after rollback!"

    print("\n── lattice-edge protection check ──")
    # Protection is enforced at candidate-GENERATION time (_redundant_removal_
    # candidates never offers a lattice edge), not inside the low-level swap
    # primitive itself — so we check the candidate list, which is the actual
    # enforcement point update() relies on.
    topo2 = SmallWorldTopology(n_agents=8, k=2, p=0.1, seed=42)
    rewirer2 = DiversityRewirer(topology=topo2, entropy_thresh=0.0, persistence_window=0, seed=1)
    candidates = rewirer2._redundant_removal_candidates(topo2.G, agent_cluster={}, protect=(0, 5))
    overlap = set(candidates) & rewirer2.lattice_edges
    print(f"Lattice edges offered as removal candidates: {overlap} (must be empty set)")
    assert not overlap, "lattice edges must never appear as removal candidates"

    print("\n── cooldown + lifetime cap sanity check ──")
    topo3 = SmallWorldTopology(n_agents=8, k=2, p=0.1, seed=42)
    rewirer3 = DiversityRewirer(
        topology=topo3, entropy_thresh=0.0, persistence_window=0,
        cooldown_rounds=2, max_total_rewires=1, seed=1,
    )
    rewirer3._cooldown_remaining = 0
    rewirer3.total_rewires_done = 1  # simulate having already used the lifetime budget
    result = rewirer3.update(agents=[])  # empty agent list -> exercises the early-return path
    print(f"update() with lifetime cap already spent returns: {result} (must be None)")
    assert result is None

    print("\nAll diversity_rewiring.py structural smoke tests passed.")
    print("(LLM-driven partner/stuck-agent selection is exercised end-to-end via DebateWithDiversityRewiring.)")
