"""
rewiring.py — Step 6: Uncertainty-guided small-world rewiring.

Implements the core contribution of the paper (Section 3):
Detect epistemically divergent agents via semantic answer clustering,
then add a shortcut edge between a low-confidence minority agent and a
high-confidence majority agent. Includes dynamic pruning and a temporal
tabu-list to maintain strict Small-World sparsity and encourage exploration.

FIX 14 (CRITICAL): entropy_thresh default lowered 0.15 -> 0.05, and rewiring
                    can now also use an *adaptive* threshold (running median
                    of past-round entropy) so it doesn't silently never fire
                    on low-entropy datasets like ARC.
FIX 15 (LOW):       logs clustering / avg-path-length after each rewire, so
                    you can see whether the SW property is still holding.
FIX 16 (MEDIUM):    embedder.encode() calls are wrapped in try/except so a
                    cold-start race condition (or empty embedding) skips that
                    round's rewire instead of crashing the whole debate.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
from typing import Optional, Tuple
from collections import Counter, defaultdict, deque
from dataclasses import dataclass

from sklearn.cluster import AgglomerativeClustering

from agent import Agent
from topology import BaseTopology, RandomTopology
from consensus import ConsensusTracker, semantic_entropy, _normalise, _get_embedder

MAX_MESSAGE_CHARS = 1500

# FIX 7 (shared with debate.py): distinct per-agent temperatures so all
# debating agents aren't sampling from an identical distribution.
ROLE_TEMPS = [0.2, 0.35, 0.4, 0.5, 0.45, 0.3, 0.5, 0.25]


# ── stateless helpers ─────────────────────────────────────────────────────────

def rewire_graph(
    G: nx.Graph,
    uncertain_agent: int,
    confident_agent: int,
) -> bool:
    """Add a shortcut edge if it doesn't already exist."""
    if uncertain_agent == confident_agent:
        return False
    if G.has_edge(uncertain_agent, confident_agent):
        return False
    G.add_edge(uncertain_agent, confident_agent)
    return True

def prune_graph(
    G: nx.Graph,
    agent_u: int,
    agent_v: int,
) -> bool:
    """Remove an edge to maintain graph sparsity."""
    if G.has_edge(agent_u, agent_v):
        G.remove_edge(agent_u, agent_v)
        return True
    return False


# ── rewirer class ─────────────────────────────────────────────────────────────

class UncertaintyRewirer:
    """
    Tracks global semantic entropy to decide WHEN to rewire.
    Finds epistemically divergent agents (minority semantic clusters) 
    and bridges them to strong anchors (majority semantic clusters).
    
    Includes FIFO pruning and a temporal Tabu list to force graph exploration.
    """

    def __init__(
        self,
        topology: BaseTopology,
        entropy_thresh: float = 0.05,  # FIX 14: 0.15 -> 0.05 (0.15 essentially
                                        # never triggered on ARC, where entropy
                                        # stays below ~0.08 for Sparse/SW).
        max_shortcuts: int = 3,
        adaptive: bool = True,         # FIX 14: prefer adaptive thresholding
    ):
        self.topology = topology
        self.entropy_thresh = entropy_thresh
        self.max_shortcuts = max_shortcuts
        self.adaptive = adaptive

        self.active_shortcuts: list[tuple[int, int]] = []
        # Temporal tabu list: remembers the last 10 pairs to prevent infinite loops
        self.recent_pairs: deque[tuple[int, int]] = deque(maxlen=10)
        self.all_historical_pairs: list[tuple[int, int]] = []
        # FIX 14: running history of observed entropy, used for the adaptive threshold
        self.entropy_history: list[float] = []

    def update(self, agents: list[Agent]) -> Optional[tuple[int, int]]:
        """
        Call at the end of each debate round.
        Checks entropy, clusters answers semantically, and dynamically rewires.
        """
        answers = [a.last_answer for a in agents]
        entropy = semantic_entropy(answers)
        self.entropy_history.append(entropy)

        # FIX 14: adaptive threshold — trigger if entropy exceeds the running
        # median of past rounds (once we have enough history), otherwise fall
        # back to the static entropy_thresh. This avoids the rewirer going
        # permanently silent on datasets where entropy never crosses a fixed
        # static bar.
        if self.adaptive and len(self.entropy_history) > 2:
            threshold = float(np.median(self.entropy_history[:-1]))
        else:
            threshold = self.entropy_thresh

        if entropy < threshold:
            return None  # agents are converging fine, no shortcut needed

        # Identify candidates based on TRUE semantic divergence
        candidates = self._get_rewire_candidates(agents)
        if not candidates:
            return None
            
        uncertain_agent, confident_agent = candidates
        uncertain_id = uncertain_agent.agent_id
        confident_id = confident_agent.agent_id
        pair = tuple(sorted((uncertain_id, confident_id)))

        # ── Temporal Tabu List Check ──
        if pair in self.recent_pairs:
            return None 

        # ── Dynamic Pruning (Maintain Sparsity) ──
        if len(self.active_shortcuts) >= self.max_shortcuts:
            old_u, old_c = self.active_shortcuts.pop(0)
            pruned = prune_graph(self.topology.G, old_u, old_c)
            if pruned:
                print(f"  [prune] Removed oldest shortcut to maintain sparsity: Agent {old_u} ↔ Agent {old_c}")

        # Add the new shortcut
        added = rewire_graph(self.topology.G, uncertain_id, confident_id)
        if added:
            self.active_shortcuts.append(pair)
            self.recent_pairs.append(pair)
            self.all_historical_pairs.append(pair)
            print(
                f"  [rewire] entropy={entropy:.3f} > {threshold:.3f} "
                f"→ shortcut added: Agent {uncertain_id} (Minority) ↔ "
                f"Agent {confident_id} (Majority) "
                f"(Active: {len(self.active_shortcuts)}/{self.max_shortcuts})"
            )
            # FIX 15: verify the SW property (high clustering, short avg path)
            # still holds after the rewire, rather than silently drifting
            # toward a denser graph as shortcuts accumulate.
            if nx.is_connected(self.topology.G):
                avg_path = nx.average_shortest_path_length(self.topology.G)
                clustering = nx.average_clustering(self.topology.G)
                print(f"  [graph] After rewire: clustering={clustering:.3f}, avg_path={avg_path:.3f}")
            return pair

        return None

    def _get_rewire_candidates(self, agents: list[Agent]) -> Optional[Tuple[Agent, Agent]]:
        """
        Groups agents into TRUE semantic clusters using SentenceTransformers. 
        Selects lowest-confidence agent from the minority group 
        and highest-confidence agent from the majority group.
        """
        valid_agents = [a for a in agents if a.last_answer and a.last_answer.strip()]
        if len(valid_agents) < 2:
            return None

        embedder = _get_embedder()
        try:
            vecs = embedder.encode([a.last_answer for a in valid_agents], normalize_embeddings=True)
        except Exception as e:
            print(f"  [rewire] Embedding failed: {e} — skipping rewire this round")
            return None
        
        # Match the threshold used in consensus.py (0.85 similarity -> 0.15 distance)
        distance_thresh = max(0.0, 1.0 - 0.85)
        
        clusterer = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=distance_thresh
        )
        cluster_ids = clusterer.fit_predict(vecs)
        
        clusters = defaultdict(list)
        for agent, cid in zip(valid_agents, cluster_ids):
            clusters[cid].append(agent)

        if len(clusters) < 2:
            return None # Everyone means the same thing, no minority to rewire

        # Sort clusters by size (largest first)
        sorted_clusters = sorted(clusters.values(), key=len, reverse=True)
        
        # Tie Handling. Ensure there is a strict majority cluster
        largest_size = len(sorted_clusters[0])
        majority_clusters = [c for c in sorted_clusters if len(c) == largest_size]
        if len(majority_clusters) > 1:
            return None # Deadlock / Tie. No clear anchor to bridge to.
            
        majority_cluster = majority_clusters[0]
        
        # Flatten all other clusters into a pool of 'minority' agents
        minority_agents = []
        for cluster in sorted_clusters[1:]:
            minority_agents.extend(cluster)
            
        uncertain_agent = min(minority_agents, key=lambda a: getattr(a, 'last_confidence', 50))
        confident_agent = max(majority_cluster, key=lambda a: getattr(a, 'last_confidence', 50))
        
        return uncertain_agent, confident_agent

    def report(self) -> str:
        if not self.all_historical_pairs:
            return "No shortcuts were ever added."
        lines = [f"Total unique shortcuts explored: {len(set(self.all_historical_pairs))}"]
        lines.append(f"Final active shortcuts ({len(self.active_shortcuts)}):")
        for u, c in self.active_shortcuts:
            lines.append(f"  Agent {u} ↔ Agent {c}")
        return "\n".join(lines)


# ── debate with rewiring ──────────────────────────────────────────────────────

def _plurality(answers: list[Optional[str]]) -> Optional[str]:
    normed = [_normalise(a) for a in answers if a]
    if not normed:
        return None
    return Counter(normed).most_common(1)[0][0]


@dataclass
class RewiredDebateResult:
    question: str
    topology_name: str
    n_agents: int
    n_rounds: int
    final_answer: Optional[str]
    consensus_history: list[float]
    entropy_history: list[float]
    shortcuts: list[tuple[int, int]]              # Currently active
    all_explored_shortcuts: list[tuple[int, int]] # Historical total
    agent_answers: list[list[Optional[str]]]
    total_tokens_approx: int = 0

    def summary(self) -> str:
        return (
            f"Question  : {self.question}\n"
            f"Topology  : {self.topology_name} ({self.n_agents} agents, {self.n_rounds} rounds run)\n"
            f"Final ans : {self.final_answer}\n"
            f"Tokens    : ~{self.total_tokens_approx}\n"
            f"Consensus : {[round(c, 3) for c in self.consensus_history]}\n"
            f"Entropy   : {[round(e, 3) for e in self.entropy_history]}\n"
            f"Shortcuts : Active={self.shortcuts} | Total Explored={len(self.all_explored_shortcuts)}"
        )


class DebateWithRewiring:
    """
    Drop-in replacement for Debate that adds uncertainty-guided
    rewiring (with pruning) after each round.
    """

    def __init__(
        self,
        topology: BaseTopology,
        n_rounds: int = 14,
        entropy_thresh: float = 0.05,   # FIX 14
        max_shortcuts: int = 3,
        verbose: bool = True,
        dataset_type: str = "mcq",      # FIX 6
        adaptive: bool = True,          # FIX 14
    ):
        self.topology = topology
        self.max_allowed_rounds = n_rounds
        self.verbose = verbose
        self.dataset_type = dataset_type
        # FIX 7: vary temperature per agent instead of every Agent sharing
        # the same default.
        self.agents: list[Agent] = [
            Agent(
                agent_id=i,
                temperature=ROLE_TEMPS[i % len(ROLE_TEMPS)],
                dataset_type=dataset_type,
            )
            for i in range(topology.n_agents)
        ]
        self.rewirer = UncertaintyRewirer(
            topology=topology,
            entropy_thresh=entropy_thresh,
            max_shortcuts=max_shortcuts,
            adaptive=adaptive,
        )
        self.tracker = ConsensusTracker(topology_name=topology.name + "_rewired")
        self.total_tokens = 0

    def _approximate_tokens(self, text: str) -> int:
        return len(text) // 4 if text else 0

    def run(self, question: str) -> RewiredDebateResult:
        agent_answers: list[list[Optional[str]]] = []
        self.total_tokens = self._approximate_tokens(question) * self.topology.n_agents

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Rewired Debate | topology={self.topology.name} | agents={self.topology.n_agents}")
            print(f"Question: {question}")
            print(f"{'='*60}")
            print("\n[Round 0] Independent responses …")

        # Round 0
        for agent in self.agents:
            agent.initial_response(question)
            self.total_tokens += self._approximate_tokens(agent.last_response)
            if self.verbose:
                print(f"  Agent {agent.agent_id} [Conf: {getattr(agent, 'last_confidence', 50)}]: {agent.last_answer}")

        answers_r0 = [a.last_answer for a in self.agents]
        self.tracker.record(0, answers_r0)
        agent_answers.append(answers_r0)

        # Rounds 1..n
        actual_rounds_run = 0
        for rnd in range(1, self.max_allowed_rounds + 1):
            actual_rounds_run = rnd
            if self.verbose:
                print(f"\n[Round {rnd}] Message passing …")

            if isinstance(self.topology, RandomTopology):
                self.topology.resample()

            # Snapshot structured neighbor summaries
            summaries_per_agent = []
            for agent in self.agents:
                neighbor_ids = self.topology.neighbors(agent.agent_id)
                summaries = [
                    {
                        "id": nid,
                        "answer": self.agents[nid].last_answer,
                        "confidence": getattr(self.agents[nid], 'last_confidence', 50),
                        "reasoning": self.agents[nid].last_response[:MAX_MESSAGE_CHARS]
                    }
                    for nid in neighbor_ids
                ]
                summaries_per_agent.append(summaries)

            # Update agents
            for agent, summaries in zip(self.agents, summaries_per_agent):
                agent.update(summaries)
                self.total_tokens += self._approximate_tokens(agent.last_response)
                if self.verbose:
                    print(f"  Agent {agent.agent_id} [Conf: {getattr(agent, 'last_confidence', 50)}]: {agent.last_answer}")

            answers = [a.last_answer for a in self.agents]
            self.tracker.record(rnd, answers)
            agent_answers.append(answers)

            if self.verbose:
                print(f"  → Consensus: {self.tracker.consensus_scores[-1]:.3f} | "
                      f"Entropy: {self.tracker.entropy_scores[-1]:.3f}")

            # Early Stopping Mechanism
            if (
                rnd > 1 
                and self.tracker.consensus_scores[-1] >= 1.0 
                and self.tracker.consensus_scores[-2] >= 1.0
            ):
                if self.verbose:
                    print(f"\n[!] Early stopping triggered at Round {rnd}: Stable consensus reached.")
                break

            # Dynamically rewire and prune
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
            total_tokens_approx=self.total_tokens
        )


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from topology import RingTopology

    topo = RingTopology(n_agents=4)
    print(f"Before rewiring: {topo.G.number_of_edges()} edges")
    added = rewire_graph(topo.G, uncertain_agent=0, confident_agent=2)
    print(f"Edge added: {added}, edges now: {topo.G.number_of_edges()}")

    # Test Pruning
    pruned = prune_graph(topo.G, agent_u=0, agent_v=2)
    print(f"Edge pruned: {pruned}, edges now: {topo.G.number_of_edges()}")

    print("\nSmoke test passed.")