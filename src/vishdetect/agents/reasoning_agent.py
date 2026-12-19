"""RAG-grounded Reasoning & XAI Agent built with langchain-core."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from vishdetect.rag.vector_store import RetrievedContext


@dataclass(frozen=True)
class ReasoningResult:
    """Grounded verdict and human-readable XAI explanation."""

    adjusted_risk: float
    verdict: str  # "VISHING", "SUSPICIOUS", or "GENUINE"
    explanation: str


_REASONING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a real-time Voice Phishing (Vishing) Security Analyst. "
            "Analyze the call transcript using the retrieved scam precedents and official "
            "anti-fraud policies. Be concise, cite the matching policy or tactic, and give a "
            "clear verdict (VISHING, SUSPICIOUS, or GENUINE).",
        ),
        (
            "human",
            "Transcript:\n{transcript}\n\n"
            "Fast Classifier Risk: {fast_risk} (Category: {category})\n\n"
            "Top Retrieved Call Precedents:\n{scam_context}\n\n"
            "Relevant Anti-Fraud Policies:\n{policy_context}\n\n"
            "Provide a 2-sentence grounded XAI explanation for the user.",
        ),
    ]
)


class RAGReasoningAgent:
    """Uses langchain-core + ChromaDB RAG context to reason over ambiguous/high-risk calls."""

    def __init__(self, llm: BaseChatModel | None = None) -> None:
        self._llm = llm
        self._chain = (_REASONING_PROMPT | llm | StrOutputParser()) if llm is not None else None

    def analyze(
        self,
        transcript: str,
        fast_risk: float,
        category: str,
        rag_context: RetrievedContext,
    ) -> ReasoningResult:
        """Fuse fast classifier output with retrieved ChromaDB evidence."""
        top_scam = rag_context.scam_matches[0] if rag_context.scam_matches else None
        top_policy = rag_context.policy_matches[0] if rag_context.policy_matches else None

        scam_sim = float(top_scam["similarity"]) if top_scam else 0.0
        scam_label = top_scam["metadata"].get("label", "unknown") if top_scam else "unknown"

        # Adjust risk using semantic similarity to confirmed vishing vs genuine precedents
        adjusted = fast_risk
        if scam_label == "vishing" and scam_sim >= 0.55:
            adjusted = min(0.99, round(max(fast_risk, 0.5 * fast_risk + 0.5 * scam_sim), 4))
        elif scam_label == "genuine" and scam_sim >= 0.65 and fast_risk < 0.50:
            adjusted = max(0.05, round(fast_risk * 0.6, 4))

        verdict = "VISHING" if adjusted >= 0.70 else ("SUSPICIOUS" if adjusted >= 0.40 else "GENUINE")

        if self._chain is not None:
            explanation = self._chain.invoke(
                {
                    "transcript": transcript,
                    "fast_risk": fast_risk,
                    "category": category,
                    "scam_context": self._format_hits(rag_context.scam_matches),
                    "policy_context": self._format_hits(rag_context.policy_matches),
                }
            )
        else:
            explanation = self._deterministic_xai(verdict, top_scam, top_policy)

        return ReasoningResult(adjusted_risk=adjusted, verdict=verdict, explanation=explanation)

    @staticmethod
    def _format_hits(hits: list[dict[str, Any]]) -> str:
        if not hits:
            return "None"
        return "\n".join(
            f"- [sim={h['similarity']}, meta={h['metadata']}] {h['text']}" for h in hits
        )

    @staticmethod
    def _deterministic_xai(
        verdict: str,
        top_scam: dict[str, Any] | None,
        top_policy: dict[str, Any] | None,
    ) -> str:
        parts = [f"Verdict: {verdict}."]
        if top_scam:
            parts.append(
                f"Closest precedent ({top_scam['metadata'].get('label')}, "
                f"sim={top_scam['similarity']}, tactic={top_scam['metadata'].get('tactic')})."
            )
        if top_policy and verdict != "GENUINE":
            parts.append(f"Policy check: {top_policy['text']}")
        return " ".join(parts)
