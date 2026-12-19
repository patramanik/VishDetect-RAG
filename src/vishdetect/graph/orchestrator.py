"""LangGraph StateGraph for VishDetect-RAG: An Agentic Retrieval-Augmented Framework for Real-Time Voice Phishing Detection."""

from __future__ import annotations

from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from vishdetect.agents.fast_classifier import FastClassifierAgent
from vishdetect.agents.reasoning_agent import RAGReasoningAgent
from vishdetect.config import SETTINGS
from vishdetect.data.dataset import ingest_into_chromadb, load_dataset, stratified_split
from vishdetect.rag.vector_store import RetrievedContext, VishingVectorStore


class CallState(TypedDict, total=False):
    """Shared state passed across agents in the LangGraph workflow."""

    transcript: str
    fast_risk: float
    predicted_category: str
    classifier_backend: str
    rag_scam_matches: list[dict[str, Any]]
    rag_policy_matches: list[dict[str, Any]]
    final_risk: float
    verdict: str
    action: str
    explanation: str


def build_vishdetect_graph(
    vector_store: VishingVectorStore | None = None,
    llm: BaseChatModel | None = None,
):
    """Compile and return the LangGraph workflow for vishing detection."""
    store = vector_store or VishingVectorStore()
    store.seed_defaults()
    if store._scam_col.count() < 1000:
        train_samples, _ = stratified_split(load_dataset(), test_ratio=0.2, seed=42)
        ingest_into_chromadb(train_samples, store=store)

    classifier = FastClassifierAgent()
    reasoner = RAGReasoningAgent(llm=llm)

    def fast_classify(state: CallState) -> CallState:
        res = classifier.classify(state["transcript"])
        return {
            "fast_risk": res.risk_score,
            "predicted_category": res.predicted_category,
            "classifier_backend": res.backend,
        }

    def route_after_fast_classify(state: CallState) -> str:
        # Fast path: clearly benign calls skip RAG + LLM reasoning to minimize latency
        if state["fast_risk"] <= SETTINGS.low_risk_threshold:
            return "decide_action"
        return "rag_retrieve"

    def rag_retrieve(state: CallState) -> CallState:
        ctx = store.retrieve_context(state["transcript"], top_k=SETTINGS.rag_top_k)
        return {
            "rag_scam_matches": ctx.scam_matches,
            "rag_policy_matches": ctx.policy_matches,
        }

    def reason_and_explain(state: CallState) -> CallState:
        ctx = RetrievedContext(
            scam_matches=state.get("rag_scam_matches", []),
            policy_matches=state.get("rag_policy_matches", []),
        )
        res = reasoner.analyze(
            transcript=state["transcript"],
            fast_risk=state["fast_risk"],
            category=state["predicted_category"],
            rag_context=ctx,
        )
        return {
            "final_risk": res.adjusted_risk,
            "verdict": res.verdict,
            "explanation": res.explanation,
        }

    def decide_action(state: CallState) -> CallState:
        risk = state.get("final_risk", state["fast_risk"])
        verdict = state.get("verdict") or ("GENUINE" if risk <= SETTINGS.low_risk_threshold else "SUSPICIOUS")
        explanation = state.get("explanation") or (
            f"Fast classifier cleared call ({state['predicted_category']}, risk={risk})."
        )

        if risk >= SETTINGS.high_risk_threshold or verdict == "VISHING":
            action = "BLOCK_CALL"
        elif risk > SETTINGS.low_risk_threshold or verdict == "SUSPICIOUS":
            action = "WARN_USER"
        else:
            action = "MONITOR"

        return {
            "final_risk": risk,
            "verdict": verdict,
            "action": action,
            "explanation": explanation,
        }

    workflow = StateGraph(CallState)
    workflow.add_node("fast_classify", fast_classify)
    workflow.add_node("rag_retrieve", rag_retrieve)
    workflow.add_node("reason_and_explain", reason_and_explain)
    workflow.add_node("decide_action", decide_action)

    workflow.add_edge(START, "fast_classify")
    workflow.add_conditional_edges(
        "fast_classify",
        route_after_fast_classify,
        {"rag_retrieve": "rag_retrieve", "decide_action": "decide_action"},
    )
    workflow.add_edge("rag_retrieve", "reason_and_explain")
    workflow.add_edge("reason_and_explain", "decide_action")
    workflow.add_edge("decide_action", END)

    return workflow.compile()
