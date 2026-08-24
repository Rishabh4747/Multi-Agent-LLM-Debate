"""
agent.py — Step 4a: Agent class for multi-agent debate.

Includes cognitive diversity, strict confidence tracking, anti-conformity
prompting, context-window management, and dataset-aware answer parsing.

FIX 4  (CRITICAL): default temperature 0.1 -> 0.4 (0.1 was near-deterministic,
                    killing answer divergence and making topology irrelevant).
FIX 5  (HIGH):      context pruning now preserves the agent's own round-0
                    independent answer (history[2]), not just system+question.
FIX 6  (HIGH):      added a GSM8K-specific numeric extractor, dispatched via
                    a `dataset_type` flag ("mcq" | "gsm8k") on the Agent.
FIX 7  (MEDIUM):    per-agent temperature variation is set by the caller
                    (debate.py / rewiring.py via ROLE_TEMPS), not hardcoded
                    identically for every agent.
FIX 26 (CRITICAL):  LLM calls now go through llm_client.call_with_retry so a
                    single transient API error doesn't crash a long run.
"""

import re
from typing import Optional, Dict, Any, List, Tuple
from llm_client import client, MODEL, call_with_retry

# Define diverse roles to introduce cognitive heterogeneity
# as discussed in the SW Multi-Agent paper.
ROLES = [
    "Skeptic", "Analyst", "Verifier", "Creative Thinker",
    "Devil's Advocate", "Logician", "Pragmatist", "Detail-Oriented Reviewer"
]

def get_system_prompt(role: str) -> str:
    """Generates a role-specific system prompt to combat blind conformity."""
    return (
        f"You are a participant in a collaborative reasoning debate playing the role of a {role}. "
        "You will be given a question and arguments from other agents. "
        "Evaluate all arguments critically. Only change your answer if the evidence is undeniably stronger than your current reasoning. "
        "Do not easily conform. "
        "Think carefully, reason step by step, and explicitly state your confidence level (0 to 100). "
        "Always end your response EXACTLY with these two lines:\n"
        "Confidence: <number>\n"
        "My answer is: <answer>"
    )


def extract_answer_and_confidence(text: str) -> Tuple[Optional[str], int]:
    """
    Base extractor — used for MCQ-style datasets (ARC, ScienceQA).
    Safely pulls the final answer and confidence out of an agent's response.
    """
    answer = None
    confidence = 50  # Default middle confidence if parsing fails

    # Extract Confidence
    conf_match = re.search(r"[Cc]onfidence:\s*(\d+)", text)
    if conf_match:
        confidence = int(conf_match.group(1))

    # Extract Answer (safely stopping at the newline)
    ans_match = re.search(r"[Mm]y answer is:?\s*([^\n]+)", text)
    if ans_match:
        answer = ans_match.group(1).strip()
    else:
        # Fallback: last non-empty line, with length safeguard against hallucination
        lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
        if lines and len(lines[-1]) < 100:
            answer = lines[-1]

    return answer, confidence


def extract_answer_gsm8k(text: str) -> Tuple[Optional[str], int]:
    """
    FIX 6: GSM8K-specific extractor — looks for the final numeric answer.
    The base MCQ extractor often grabs the surrounding sentence rather than
    the bare number, which silently breaks GSM8K accuracy comparisons.
    """
    confidence = 50
    conf_match = re.search(r"[Cc]onfidence:\s*(\d+)", text)
    if conf_match:
        confidence = int(conf_match.group(1))

    # Preferred: GSM8K-style "#### <number>" terminator, if the agent used it
    gsm_match = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if gsm_match:
        return gsm_match.group(1).replace(",", ""), confidence

    # Next preferred: "My answer is: <number...>" tag, pull the number out of it
    ans_match = re.search(r"[Mm]y answer is:?\s*([^\n]+)", text)
    if ans_match:
        nums_in_tag = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", ans_match.group(1))
        if nums_in_tag:
            return nums_in_tag[-1].replace(",", ""), confidence

    # Fallback: last number anywhere in the response
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    answer = nums[-1].replace(",", "") if nums else None
    return answer, confidence


class Agent:
    """
    A single debating agent backed by an LLM.

    Attributes:
        agent_id        : unique int identifier
        role            : assigned cognitive role for diversity
        dataset_type    : "mcq" (ARC/ScienceQA) or "gsm8k" — controls answer parsing
        history         : conversation history sent to the LLM
        last_response   : raw text of the last LLM output
        last_answer     : extracted answer string
        last_confidence : extracted confidence int (0-100)
    """

    def __init__(
        self,
        agent_id: int,
        role: Optional[str] = None,
        temperature: float = 0.4,          # FIX 4: 0.1 -> 0.4
        dataset_type: str = "mcq",          # FIX 6
    ):
        self.agent_id = agent_id
        # Assign a role based on ID if not explicitly provided
        self.role = role or ROLES[agent_id % len(ROLES)]
        self.temperature = temperature
        self.dataset_type = dataset_type

        self.history: List[Dict[str, str]] = [{"role": "system", "content": get_system_prompt(self.role)}]
        self.last_response: str = ""
        self.last_answer: Optional[str] = None
        self.last_confidence: int = 50

    # ------------------------------------------------------------------
    # Dataset-aware parsing dispatch (FIX 6)
    # ------------------------------------------------------------------
    def _parse(self, text: str) -> Tuple[Optional[str], int]:
        if self.dataset_type == "gsm8k":
            return extract_answer_gsm8k(text)
        return extract_answer_and_confidence(text)

    # ------------------------------------------------------------------
    # Round 0: answer the question independently
    # ------------------------------------------------------------------
    def initial_response(self, question: str) -> str:
        self.history.append({"role": "user", "content": f"Question: {question}"})
        response = self._call_llm()
        self.last_answer, self.last_confidence = self._parse(response)
        return response

    # ------------------------------------------------------------------
    # Round t>0: read neighbors' views and update
    # ------------------------------------------------------------------
    def update(self, neighbors: List[Dict[str, Any]]) -> str:
        """
        neighbors: list of dicts. Expected keys: 'id', 'answer', 'confidence', 'reasoning'
        Structured neighbor data avoids the anonymous/truncation issue.
        """
        if not neighbors:
            prompt = "No new information from neighbors. Critically re-evaluate and confirm or revise your answer."
        else:
            joined = "\n\n".join(
                f"--- Agent {n['id']} ---\n"
                f"Confidence: {n['confidence']}\n"
                f"Answer: {n['answer']}\n"
                f"Reasoning: {n['reasoning']}"
                for n in neighbors
            )
            prompt = (
                f"Here are the arguments from your neighboring agents:\n\n{joined}\n\n"
                "Evaluate each argument critically based on your own reasoning. "
                "Only change your answer if their evidence is stronger than yours. "
                "State your reasoning, then output your Confidence and Final Answer exactly as formatted in the system instructions."
            )

        self.history.append({"role": "user", "content": prompt})

        # --- Context Explosion Prevention (FIX 5) ---
        # Old behaviour kept [system, question] + last 4 messages, which silently
        # dropped history[2] — the agent's own independent round-0 reasoning —
        # after round 3, making agents forget their original stance and drift
        # toward conformity. Now we always keep the first THREE messages
        # (system, question, own initial answer) plus the last 4 debate turns.
        if len(self.history) > 9:
            self.history = self.history[:3] + self.history[-4:]

        response = self._call_llm()
        self.last_answer, self.last_confidence = self._parse(response)
        return response

    # ------------------------------------------------------------------
    # Internal: call the LLM with managed history (FIX 26: retry/backoff)
    # ------------------------------------------------------------------
    def _call_llm(self) -> str:
        completion = call_with_retry(lambda: client.chat.completions.create(
            model=MODEL,
            messages=self.history,
            max_tokens=512,
            temperature=self.temperature,
        ))
        response = completion.choices[0].message.content.strip()
        self.last_response = response
        self.history.append({"role": "assistant", "content": response})
        return response

    def __repr__(self):
        return (
            f"Agent(id={self.agent_id}, role='{self.role}', "
            f"dataset_type={self.dataset_type!r}, temp={self.temperature}, "
            f"conf={self.last_confidence}, answer={self.last_answer!r})"
        )
