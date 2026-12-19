# System Architecture

This project implements an **Agentic AI + RAG Voice Phishing (Vishing) Detection System** inspired by the **VishDetect** paper (*Patra et al.*), extended for real-time streaming audio, zero-day scam adaptation, and grounded Explainable AI (XAI).

## High-Level Pipeline

```text
[Call Audio / WAV]
        |
        v
[StreamingSTTAgent]
(faster-whisper + silero-vad)
        |
        v
[FastClassifierAgent]
(DistilBERT / Heuristic Fallback)
        |
        +--- risk <= 0.35 (Fast Path) --------+
        |                                      |
        v  risk > 0.35 (Escalation Path)       |
[rag_retrieve]                                 |
(ChromaDB + all-MiniLM-L6-v2)                  |
        |                                      |
        v                                      |
[RAGReasoningAgent]                            |
(langchain-core + grounded XAI)                |
        |                                      |
        +--------------------------------------+
        |
        v
[decide_action]
(MONITOR | WARN_USER | BLOCK_CALL)
```

## Components

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Configuration** | [`config.py`](../src/vishdetect/config.py) | Centralizes model names, ChromaDB paths, and escalation thresholds (`low_risk_threshold = 0.35`, `high_risk_threshold = 0.80`). |
| **Streaming STT Agent** | [`stt_agent.py`](../src/vishdetect/agents/stt_agent.py) | Uses `faster-whisper` (`tiny.en`, `int8` on CPU) with `vad_filter=True` to transcribe call audio segments with low latency. |
| **Fast Classifier Agent** | [`fast_classifier.py`](../src/vishdetect/agents/fast_classifier.py) | Runs fine-tuned `distilbert-base-uncased` on CPU when weights exist in `models/distilbert_vishdetect/`, or a fast regex/heuristic scorer when weights are not yet trained. |
| **Vector Store (RAG)** | [`vector_store.py`](../src/vishdetect/rag/vector_store.py) | Manages persistent `chromadb` collections using `sentence-transformers/all-MiniLM-L6-v2` embeddings. |
| **RAG Reasoning Agent** | [`reasoning_agent.py`](../src/vishdetect/agents/reasoning_agent.py) | Uses `langchain-core` (`ChatPromptTemplate`) to fuse the fast classifier score with retrieved scam precedents and anti-fraud policies into a verdict and XAI explanation. |
| **LangGraph Orchestrator** | [`orchestrator.py`](../src/vishdetect/graph/orchestrator.py) | Compiles the `StateGraph(CallState)` with conditional routing so benign calls skip RAG/LLM overhead. |

## Design Decisions for Lightweight Devices
1. **Conditional Escalation**: Benign calls (`fast_risk <= 0.35`) bypass vector search and LLM reasoning, keeping average per-chunk latency minimal.
2. **CPU-First Models**: `tiny.en` (`int8`), `all-MiniLM-L6-v2` (22M params), and `DistilBERT` (66M params) are selected to run without a dedicated GPU.
3. **Offline-Safe Fallback**: `RAGReasoningAgent` and `FastClassifierAgent` both work without external API keys or pre-trained checkpoints, making local development and testing deterministic.
