"""
rewiring.py — Step 6: Uncertainty-guided small-world rewiring.

Implements the core contribution of the paper (Section 3):
detect epistemically divergent agents via semantic entropy,
then add a shortcut edge between the most uncertain and most
confident agents to form a controllable small-world topology.

Key classes / functions:
    UncertaintyRewirer     — attaches to a Debate and rewires after each round
    rewire_graph()         — stateless helper, adds one shortcut to a nx.Graph
    DebateWithRewiring     — drop-in replacement for Debate with rewiring built in
"""

from __future__ import annotations

import networkx as nx
from typing import Optional

from agent import Agent
from topology import BaseTopology, SmallWorldTopology
from consensus import ConsensusTracker, semantic_entropy, _normalise


# ── stateless helper ──────────────────────────────────────────────────────────

def rewire_graph(
    G: nx.Graph,
    uncertain_agent: int,
    confident_agent: int,
) -> bool:
    """
    Add a shortcut edge between uncertain_agent and confident_agent
    if it doesn't already exist.

    Returns True if an edge was added, False if it already existed.
    """
    if uncertain_agent == confident_agent:
        return False
    if G.has_edge(uncertain_agent, confident_agent):
        return False
    G.add_edge(uncertain_agent, confident_agent)
    return True


# ── rewirer class ─────────────────────────────────────────────────────────────

class UncertaintyRewirer:
    """
    Tracks per-agent answer history and decides when + where to add
    shortcut edges based on semantic entropy.

    Parameters
    ----------
    topology        : the BaseTopology whose graph will be modified in-place
    entropy_thresh  : add a shortcut when global entropy exceeds this value
    max_shortcuts   : stop adding shortcuts after this many have been added
    """

    def __init__(
        self,
        topology: BaseTopology,
        entropy_thresh: float = 0.3,
        max_shortcuts: int = 3,
    ):
        self.topology = topology
        self.entropy_thresh = entropy_thresh
        self.max_shortcuts = max_shortcuts
        self.shortcuts_added: list[tuple[int, int]] = []
        self._answer_history: dict[int, list[Optional[str]]] = {}

    def update(self, agents: list[Agent]) -> Optional[tuple[int, int]]:
        """
        Call at the end of each debate round.
        Records answers, checks entropy, and rewires if needed.

        Returns the (uncertain, confident) pair if a shortcut was added,
        else None.
        """
        # Record this round's answers
        answers = [a.last_answer for a in agents]
        for i, ans in enumerate(answers):
            self._answer_history.setdefault(i, []).append(ans)

        # Check if we should rewire
        if len(self.shortcuts_added) >= self.max_shortcuts:
            return None

        entropy = semantic_entropy(answers)
        if entropy < self.entropy_thresh:
            return None  # agents are converging fine, no shortcut needed

        # Identify most uncertain and most confident agents
        uncertain_id = self._most_uncertain()
        confident_id = self._most_confident()

        added = rewire_graph(self.topology.G, uncertain_id, confident_id)
        if added:
            self.shortcuts_added.append((uncertain_id, confident_id))
            print(
                f"  [rewire] entropy={entropy:.3f} > {self.entropy_thresh} "
                f"→ shortcut added: Agent {uncertain_id} ↔ Agent {confident_id} "
                f"(total shortcuts: {len(self.shortcuts_added)})"
            )
            return (uncertain_id, confident_id)

        return None

    def _most_uncertain(self) -> int:
        """Agent with the most answer flips (highest instability)."""
        flip_counts = {}
        for agent_id, history in self._answer_history.items():
            normed = [_normalise(a) for a in history]
            flips = sum(1 for i in range(1, len(normed)) if normed[i] != normed[i - 1])
            flip_counts[agent_id] = flips
        return max(flip_counts, key=flip_counts.get)

    def _most_confident(self) -> int:
        """Agent with the fewest answer flips (highest stability)."""
        flip_counts = {}
        for agent_id, history in self._answer_history.items():
            normed = [_normalise(a) for a in history]
            flips = sum(1 for i in range(1, len(normed)) if normed[i] != normed[i - 1])
            flip_counts[agent_id] = flips
        return min(flip_counts, key=flip_counts.get)

    def report(self) -> str:
        if not self.shortcuts_added:
            return "No shortcuts were added."
        lines = [f"Shortcuts added ({len(self.shortcuts_added)}):"]
        for u, c in self.shortcuts_added:
            lines.append(f"  Agent {u} (uncertain) ↔ Agent {c} (confident)")
        return "\n".join(lines)


# ── debate with rewiring ──────────────────────────────────────────────────────

from dataclasses import dataclass, field
from collections import Counter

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
    shortcuts: list[tuple[int, int]]
    agent_answers: list[list[Optional[str]]]

    def summary(self) -> str:
        return (
            f"Question  : {self.question}\n"
            f"Topology  : {self.topology_name} ({self.n_agents} agents, {self.n_rounds} rounds)\n"
            f"Final ans : {self.final_answer}\n"
            f"Consensus : {[round(c, 3) for c in self.consensus_history]}\n"
            f"Entropy   : {[round(e, 3) for e in self.entropy_history]}\n"
            f"Shortcuts : {self.shortcuts}"
        )


class DebateWithRewiring:
    """
    Drop-in replacement for Debate that adds uncertainty-guided
    rewiring after each round.

    Parameters
    ----------
    topology        : start topology (typically RingTopology for rewiring to make sense)
    n_rounds        : debate rounds
    entropy_thresh  : semantic entropy threshold to trigger rewiring
    max_shortcuts   : max shortcut edges to add across all rounds
    verbose         : print per-round info
    """

    def __init__(
        self,
        topology: BaseTopology,
        n_rounds: int = 5,
        entropy_thresh: float = 0.3,
        max_shortcuts: int = 3,
        verbose: bool = True,
    ):
        self.topology = topology
        self.n_rounds = n_rounds
        self.verbose = verbose
        self.agents: list[Agent] = [
            Agent(agent_id=i) for i in range(topology.n_agents)
        ]
        self.rewirer = UncertaintyRewirer(
            topology=topology,
            entropy_thresh=entropy_thresh,
            max_shortcuts=max_shortcuts,
        )
        self.tracker = ConsensusTracker(topology_name=topology.name + "_rewired")

    def run(self, question: str) -> RewiredDebateResult:
        agent_answers: list[list[Optional[str]]] = []

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Rewired Debate | topology={self.topology.name} | agents={self.topology.n_agents}")
            print(f"Question: {question}")
            print(f"{'='*60}")
            print("\n[Round 0] Independent responses …")

        # Round 0
        for agent in self.agents:
            agent.initial_response(question)
            if self.verbose:
                print(f"  Agent {agent.agent_id}: {agent.last_answer}")

        answers_r0 = [a.last_answer for a in self.agents]
        self.tracker.record(0, answers_r0)
        agent_answers.append(answers_r0)

        # Rounds 1..n
        for rnd in range(1, self.n_rounds + 1):
            if self.verbose:
                print(f"\n[Round {rnd}] Message passing …")

            # Snapshot neighbor summaries (before any updates)
            summaries_per_agent = []
            for agent in self.agents:
                neighbor_ids = self.topology.neighbors(agent.agent_id)
                summaries = [self.agents[nid].last_response[:300] for nid in neighbor_ids]
                summaries_per_agent.append(summaries)

            # Update agents
            for agent, summaries in zip(self.agents, summaries_per_agent):
                agent.update(summaries)
                if self.verbose:
                    print(f"  Agent {agent.agent_id}: {agent.last_answer}")

            answers = [a.last_answer for a in self.agents]
            self.tracker.record(rnd, answers)
            agent_answers.append(answers)

            if self.verbose:
                print(f"  → Consensus: {self.tracker.consensus_scores[-1]:.3f} | "
                      f"Entropy: {self.tracker.entropy_scores[-1]:.3f}")

            # Rewire if needed
            self.rewirer.update(self.agents)

        final_answer = _plurality([a.last_answer for a in self.agents])

        if self.verbose:
            print(f"\n[Done] Final answer: {final_answer}")
            print(self.rewirer.report())

        return RewiredDebateResult(
            question=question,
            topology_name=self.topology.name,
            n_agents=self.topology.n_agents,
            n_rounds=self.n_rounds,
            final_answer=final_answer,
            consensus_history=self.tracker.consensus_scores,
            entropy_history=self.tracker.entropy_scores,
            shortcuts=self.rewirer.shortcuts_added,
            agent_answers=agent_answers,
        )


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from topology import RingTopology

    topo = RingTopology(n_agents=4)
    print(f"Before rewiring: {topo.G.number_of_edges()} edges")
    added = rewire_graph(topo.G, uncertain_agent=0, confident_agent=2)
    print(f"Edge added: {added}, edges now: {topo.G.number_of_edges()}")

    # Try adding the same edge again (should return False)
    added2 = rewire_graph(topo.G, uncertain_agent=0, confident_agent=2)
    print(f"Duplicate edge added: {added2}")

    print("\nSmoke test passed.")