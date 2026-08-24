"""
debate.py — Step 4b: Multi-agent debate orchestrator.

Ties together: topology (Step 3) + agents (Step 4a) + consensus
tracking (Step 5) in one clean loop.

FIX 7  (MEDIUM):   per-agent temperature variation (ROLE_TEMPS) assigned here
                    rather than every agent sharing Agent's default temperature.
FIX 8  (MEDIUM):   token counting now uses tiktoken instead of len//4 heuristic.
FIX 9  (HIGH):     renamed the local string-matching consensus_score to
                    `_string_consensus_score` to avoid silent confusion with
                    consensus.py's semantic-clustering `consensus_score`. This
                    one is for fast in-loop control only, never for reported metrics.
FIX 10 (MEDIUM):   added an `early_stop` flag so paper-comparison runs (which
                    need identical round counts across topologies for aligned
                    Figure-3-style plots) can disable early stopping.
FIX 11 (MEDIUM):   neighbor `reasoning` text is now truncated (MAX_REASONING_CHARS)
                    before being sent to other agents, to prevent context blow-up
                    on high-degree topologies (e.g. fully-connected).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from collections import Counter

try:
    import tiktoken
    _enc = tiktoken.encoding_for_model("gpt-4o-mini")
except Exception:
    # FIX 8 fallback: if tiktoken or the specific encoding isn't available
    # (e.g. offline environment, unknown model alias), fall back to a
    # generic encoding rather than crashing the whole run.
    try:
        import tiktoken
        _enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        tiktoken = None
        _enc = None

from agent import Agent
from topology import BaseTopology, RandomTopology

MAX_REASONING_CHARS = 800  # FIX 11

# FIX 7: distinct per-agent temperatures so the 8 debating agents are not
# all sampling from an identical distribution. Cycled if n_agents > 8.
ROLE_TEMPS = [0.2, 0.35, 0.4, 0.5, 0.45, 0.3, 0.5, 0.25]


# ── answer normalisation ───────────────────────────────────────────────────────

def _normalise(answer: Optional[str]) -> str:
    """Lower-case, strip punctuation for majority-vote comparison."""
    if not answer:
        return ""
    import re
    return re.sub(r"[^\w\s]", "", answer.lower()).strip()


# ── internal fast-check consensus metric (FIX 9) ───────────────────────────────

def _string_consensus_score(agents: list[Agent]) -> float:
    """
    Fast string-matching consensus for internal loop control only
    (printing per-round progress, early-stop checks).

    Do NOT use this for reported/plotted metrics — use consensus.py's
    `consensus_score` / `collective_semantic_entropy` instead, which cluster
    semantically-equivalent answers rather than relying on exact string match.
    These two will legitimately disagree (e.g. "Paris" vs "The city is Paris").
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
            f"Tokens Used: ~{self.total_tokens_approx}",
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
            "total_tokens_approx": self.total_tokens_approx
        }


# ── main class ─────────────────────────────────────────────────────────────────

class Debate:
    """
    Orchestrates a full multi-agent debate over `n_rounds` rounds.

    Parameters
    ----------
    topology     : any BaseTopology subclass (Ring, SW, Fully-connected, Random)
    n_rounds     : number of update rounds after the initial independent response
    verbose      : if True, prints per-round summaries to stdout
    dataset_type : "mcq" or "gsm8k" — controls each Agent's answer parsing (FIX 6)
    early_stop   : if True (default), stops early once consensus is stable for
                   2 consecutive rounds. FIX 10: set False for paper-comparison
                   experiments so every topology runs the same number of rounds
                   and consensus trajectories stay aligned on the x-axis.
    """

    def __init__(
        self,
        topology: BaseTopology,
        n_rounds: int = 14,
        verbose: bool = True,
        dataset_type: str = "mcq",
        early_stop: bool = True,
    ):
        self.topology = topology
        self.n_rounds = n_rounds
        self.verbose = verbose
        self.dataset_type = dataset_type
        self.early_stop = early_stop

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
        self.total_tokens = 0

    def _approximate_tokens(self, text: str) -> int:
        """FIX 8: exact tiktoken count instead of the len//4 heuristic (was off
        by up to ~25%, especially for code-mixed or non-English text). Falls
        back to the old heuristic only if tiktoken is unavailable."""
        if not text:
            return 0
        if _enc is not None:
            return len(_enc.encode(text))
        return len(text) // 4

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def run(self, question: str) -> DebateResult:
        consensus_history: list[float] = []
        agent_answers: list[list[Optional[str]]] = []
        self.total_tokens = self._approximate_tokens(question) * self.topology.n_agents

        # ── Round 0: independent responses ───────────────────────────
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Debate | topology={self.topology.name} | agents={self.topology.n_agents}")
            print(f"Question: {question}")
            print(f"{'='*60}")
            print("\n[Round 0] Independent responses …")

        for agent in self.agents:
            agent.initial_response(question)
            self.total_tokens += self._approximate_tokens(agent.last_response)
            if self.verbose:
                print(f"  Agent {agent.agent_id} ({agent.role}) [Conf: {agent.last_confidence}]: {agent.last_answer}")

        consensus_history.append(_string_consensus_score(self.agents))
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

            # Collect structured neighbor summaries for every agent before any updates
            summaries_per_agent: list[list[Dict[str, Any]]] = []
            for agent in self.agents:
                neighbor_ids = self.topology.neighbors(agent.agent_id)

                # FIX 11: truncate neighbor reasoning before passing it on, to
                # avoid context blow-up on high-degree topologies (e.g. one
                # agent in a fully-connected graph sees 7 neighbors x full
                # responses every round).
                summaries = [
                    {
                        "id": nid,
                        "answer": self.agents[nid].last_answer,
                        "confidence": getattr(self.agents[nid], 'last_confidence', 50),
                        "reasoning": self.agents[nid].last_response[:MAX_REASONING_CHARS]
                    }
                    for nid in neighbor_ids
                ]
                summaries_per_agent.append(summaries)

            # Now update each agent with its neighbors' snapshots
            for agent, summaries in zip(self.agents, summaries_per_agent):
                agent.update(summaries)
                self.total_tokens += self._approximate_tokens(agent.last_response)

                if self.verbose:
                    print(f"  Agent {agent.agent_id} [Conf: {agent.last_confidence}]: {agent.last_answer}")

            current_consensus = _string_consensus_score(self.agents)
            consensus_history.append(current_consensus)
            agent_answers.append([a.last_answer for a in self.agents])

            if self.verbose:
                print(f"  → Consensus: {current_consensus:.3f}")

            # ── Early Stopping Mechanism (FIX 10: now gated by self.early_stop) ──
            if self.early_stop and rnd > 1 and consensus_history[-1] >= 1.0 and consensus_history[-2] >= 1.0:
                if self.verbose:
                    print(f"\n[!] Early stopping triggered at Round {rnd}: Stable consensus reached.")
                break

        # ──  plurality vote ──────────────────────────────
        all_answers = [_normalise(a.last_answer) for a in self.agents if a.last_answer]
        final_answer = (
            Counter(all_answers).most_common(1)[0][0] if all_answers else None
        )

        if self.verbose:
            print(f"\n[Done] Final answer (plurality): {final_answer}")
            print(f"Approximate Tokens Used: {self.total_tokens}")

        return DebateResult(
            question=question,
            topology_name=self.topology.name,
            n_agents=self.topology.n_agents,
            n_rounds=self.n_rounds, # Note: if early stopped, this tracks the *max* allowed rounds
            final_answer=final_answer,
            consensus_history=consensus_history,
            agent_answers=agent_answers,
            total_tokens_approx=self.total_tokens
        )


# ── quick smoke-test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from topology import SmallWorldTopology

    topo = SmallWorldTopology(n_agents=4, p=0.1)   # small for a quick test
    debate = Debate(topology=topo, n_rounds=3, verbose=True, early_stop=True)
    result = debate.run("Is moon landing of humans fake or real?")

    print("\n--- Summary ---")
    print(result.summary())
