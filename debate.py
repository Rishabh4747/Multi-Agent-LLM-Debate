"""
debate.py — Step 4b: Multi-agent debate orchestrator.

Ties together: topology (Step 3) + agents (Step 4a) + consensus
tracking (Step 5) in one clean loop.

Usage:
    from debate import Debate
    from topology import SmallWorldTopology

    topo = SmallWorldTopology(n_agents=8, p=0.3)
    debate = Debate(topology=topo, n_rounds=3)
    result = debate.run(question="What is 17 × 24?")
    print(result)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional
from collections import Counter

from agent import Agent
from topology import BaseTopology, RandomTopology


# ── answer normalisation ───────────────────────────────────────────────────────

def _normalise(answer: Optional[str]) -> str:
    """Lower-case, strip punctuation for majority-vote comparison."""
    if not answer:
        return ""
    import re
    return re.sub(r"[^\w\s]", "", answer.lower()).strip()


# ── consensus metric ──────────────────────────────────────────────────────────

def consensus_score(agents: list[Agent]) -> float:
    """
    Fraction of agents that agree with the plurality answer.
    1.0 = full consensus, 1/n = total disagreement.
    """
    answers = [_normalise(a.last_answer) for a in agents if a.last_answer]
    if not answers:
        return 0.0
    most_common_count = Counter(answers).most_common(1)[0][1]
    return most_common_count / len(answers)


# ── result container ──────────────────────────────────────────────────────────

@dataclass
class DebateResult:
    question: str
    topology_name: str
    n_agents: int
    n_rounds: int
    final_answer: Optional[str]
    consensus_history: list[float]          # consensus score per round (0..n_rounds)
    agent_answers: list[list[Optional[str]]] # answers[round][agent_id]
    total_tokens_approx: int = 0

    def summary(self) -> str:
        lines = [
            f"Question   : {self.question}",
            f"Topology   : {self.topology_name}  ({self.n_agents} agents, {self.n_rounds} rounds)",
            f"Final ans  : {self.final_answer}",
            f"Consensus  : {[round(c, 3) for c in self.consensus_history]}",
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "topology": self.topology_name,
            "n_agents": self.n_agents,
            "n_rounds": self.n_rounds,
            "final_answer": self.final_answer,
            "consensus_history": self.consensus_history,
            "agent_answers": self.agent_answers,
        }


# ── main class ─────────────────────────────────────────────────────────────────

class Debate:
    """
    Orchestrates a full multi-agent debate over `n_rounds` rounds.

    Parameters
    ----------
    topology  : any BaseTopology subclass (Ring, SW, Fully-connected, Random)
    n_rounds  : number of update rounds after the initial independent response
    verbose   : if True, prints per-round summaries to stdout
    """

    def __init__(
        self,
        topology: BaseTopology,
        n_rounds: int = 3,
        verbose: bool = True,
    ):
        self.topology = topology
        self.n_rounds = n_rounds
        self.verbose = verbose
        self.agents: list[Agent] = [
            Agent(agent_id=i) for i in range(topology.n_agents)
        ]

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(self, question: str) -> DebateResult:
        consensus_history: list[float] = []
        agent_answers: list[list[Optional[str]]] = []

        # ── Round 0: independent responses ───────────────────────────
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Debate | topology={self.topology.name} | agents={self.topology.n_agents}")
            print(f"Question: {question}")
            print(f"{'='*60}")
            print("\n[Round 0] Independent responses …")

        for agent in self.agents:
            agent.initial_response(question)
            if self.verbose:
                print(f"  Agent {agent.agent_id}: {agent.last_answer}")

        consensus_history.append(consensus_score(self.agents))
        agent_answers.append([a.last_answer for a in self.agents])

        if self.verbose:
            print(f"  → Consensus: {consensus_history[-1]:.3f}")

        # ── Rounds 1..n_rounds: message passing ──────────────────────
        for rnd in range(1, self.n_rounds + 1):
            if self.verbose:
                print(f"\n[Round {rnd}] Message passing …")

            # For random topology, resample edges each round (paper's 'Rand')
            if isinstance(self.topology, RandomTopology):
                self.topology.resample()

            # Collect neighbor summaries for every agent before any updates
            # (snapshot so agents see the *previous* round's answers)
            summaries_per_agent: list[list[str]] = []
            for agent in self.agents:
                neighbor_ids = self.topology.neighbors(agent.agent_id)
                summaries = [
                    self.agents[nid].last_response[:300]   # truncate to ~300 chars
                    for nid in neighbor_ids
                ]
                summaries_per_agent.append(summaries)

            # Now update each agent with its neighbors' snapshots
            for agent, summaries in zip(self.agents, summaries_per_agent):
                agent.update(summaries)
                if self.verbose:
                    print(f"  Agent {agent.agent_id}: {agent.last_answer}")

            consensus_history.append(consensus_score(self.agents))
            agent_answers.append([a.last_answer for a in self.agents])

            if self.verbose:
                print(f"  → Consensus: {consensus_history[-1]:.3f}")

        # ── Final answer: plurality vote ──────────────────────────────
        all_answers = [_normalise(a.last_answer) for a in self.agents if a.last_answer]
        final_answer = (
            Counter(all_answers).most_common(1)[0][0] if all_answers else None
        )

        if self.verbose:
            print(f"\n[Done] Final answer (plurality): {final_answer}")

        return DebateResult(
            question=question,
            topology_name=self.topology.name,
            n_agents=self.topology.n_agents,
            n_rounds=self.n_rounds,
            final_answer=final_answer,
            consensus_history=consensus_history,
            agent_answers=agent_answers,
        )


# ── quick smoke-test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from topology import SmallWorldTopology

    topo = SmallWorldTopology(n_agents=4, p=0.3)   # small for a quick test
    debate = Debate(topology=topo, n_rounds=2, verbose=True)
    result = debate.run("Is moon landing of humans fake or real?")

    print("\n--- Summary ---")
    print(result.summary())