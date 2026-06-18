"""
agent.py — Step 4a: Agent class for multi-agent debate.

Each agent maintains its own conversation history and updates
its belief by reading summaries of its neighbors' responses.
"""

import re
from typing import Optional
from llm_client import client, MODEL


SYSTEM_PROMPT = """You are a participant in a collaborative reasoning debate.
You will be given a question and may receive arguments from other agents.
Think carefully, reason step by step, and give your best answer.
Always end your response with: 'My answer is: <answer>'"""


def extract_answer(text: str) -> Optional[str]:
    """Pull the final answer out of an agent's response."""
    match = re.search(r"[Mm]y answer is:?\s*(.+)", text)
    if match:
        return match.group(1).strip()
    # Fallback: last non-empty line
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return lines[-1] if lines else None


class Agent:
    """
    A single debating agent backed by an LLM.

    Attributes:
        agent_id    : unique int identifier
        history     : full conversation history sent to the LLM each round
        last_answer : most recently extracted answer string
    """

    def __init__(self, agent_id: int):
        self.agent_id = agent_id
        self.history: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.last_response: str = ""
        self.last_answer: Optional[str] = None

    # ------------------------------------------------------------------
    # Round 0: answer the question independently
    # ------------------------------------------------------------------
    def initial_response(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})
        response = self._call_llm()
        self.last_answer = extract_answer(response)
        return response

    # ------------------------------------------------------------------
    # Round t>0: read neighbors' views and update
    # ------------------------------------------------------------------
    def update(self, neighbor_summaries: list[str]) -> str:
        """
        neighbor_summaries: list of strings, one per neighbor.
        Each string is a short excerpt/answer from that neighbor.
        """
        if not neighbor_summaries:
            # Isolated agent — just re-affirm
            prompt = "No new information from neighbors. Confirm or revise your answer."
        else:
            joined = "\n".join(
                f"- Agent: {s}" for s in neighbor_summaries
            )
            prompt = (
                f"Here are arguments from your neighboring agents:\n{joined}\n\n"
                "Consider these perspectives. Do you want to revise your answer? "
                "Reason through it and state your final answer."
            )

        self.history.append({"role": "user", "content": prompt})
        response = self._call_llm()
        self.last_answer = extract_answer(response)
        return response

    # ------------------------------------------------------------------
    # Internal: call the LLM with full history
    # ------------------------------------------------------------------
    def _call_llm(self) -> str:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=self.history,
            max_tokens=512,
            temperature=0.7,
        )
        response = completion.choices[0].message.content.strip()
        self.last_response = response
        self.history.append({"role": "assistant", "content": response})
        return response

    def __repr__(self):
        return f"Agent(id={self.agent_id}, answer={self.last_answer!r})"