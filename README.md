# VishDetect-RAG: Agentic AI + RAG Voice Phishing Detection

An agentic, Retrieval-Augmented Generation (RAG) Voice Phishing (Vishing) detection framework inspired by the **VishDetect** paper (*Patra et al.*). Built for low-latency CPU and edge environments, it combines a **DistilBERT + ALBERT** lightweight transformer ensemble with **ChromaDB** semantic retrieval and **LangGraph** conditional orchestration.

---

## Key Features
* **Two-Model Lightweight Ensemble**: Combines fine-tuned `distilbert-base-uncased` (65% weight) and `albert-base-v2` (35% weight) for fast, accurate CPU inference, with single-model and heuristic fallbacks.
* **Conditional Agentic Routing (`LangGraph`)**: Clearly benign calls (`risk <= 0.35`) take a low-latency fast path directly to `MONITOR`; suspicious calls (`risk > 0.35`) escalate to RAG retrieval and reasoning.
* **RAG & Zero-Day Adaptation (`ChromaDB` + `all-MiniLM-L6-v2`)**: Stores historical scam/genuine call transcripts (`vishing_patterns`) and anti-fraud rules (`institution_policies`) using compact 384-dimensional embeddings (~22M params) for fast local similarity search and runtime pattern updates.
* **Grounded Explainable AI (XAI)**: `RAGReasoningAgent` (`langchain-core`) explains *why* a call is flagged by citing the closest historical scam precedent and violated institution policy (works both offline and with any `BaseChatModel` LLM).
* **Streaming Speech-to-Text**: `StreamingSTTAgent` wraps `faster-whisper` (`tiny.en`, `int8`) with Silero VAD filtering for audio-to-text transcription.

---

## Architecture

```text
[Call Audio / WAV]
        |
        v
[StreamingSTTAgent]          (faster-whisper + silero-vad)
        |
        v
[FastClassifierAgent]        (DistilBERT 0.65 + ALBERT 0.35)
        |
        +--- risk <= 0.35 (Fast Path) --------+
        |                                     |
        v  risk > 0.35 (Escalation Path)      |
[ChromaDB RAG Retrieval]     (all-MiniLM-L6-v2, top-k=3)
        |                                     |
        v                                     |
[RAGReasoningAgent]          (langchain-core + grounded XAI)
        |                                     |
        +-------------------------------------+
        |
        v
[decide_action]              (MONITOR | WARN_USER | BLOCK_CALL)
```

---

## Tech Stack
* **Agentic Orchestration**: `langgraph`, `langchain-core`
* **Vector Database & Embeddings**: `chromadb`, `sentence-transformers/all-MiniLM-L6-v2`
* **Lightweight Classifiers**: `transformers`, `torch`, `accelerate` (`distilbert-base-uncased`, `albert-base-v2`)
* **Streaming STT**: `faster-whisper`, `silero-vad`

---

## Project Structure

```text
d:\VishDetect\
├── dataset/
│   ├── combined_vishing.jsonl             # 3,668 balanced samples (1,834 vishing / 1,834 genuine)
│   ├── train.jsonl                        # 2,934 training samples (80% stratified)
│   └── test.jsonl                         # 734 held-out test samples (20% stratified)
├── data/
│   ├── DATA_SOURCES.md                    # Dataset provenance & URLs
│   └── kaggle_vishing.jsonl               # 800 Kaggle call transcripts (400 vishing / 400 genuine)
├── docs/
│   ├── architecture.md                    # System architecture, LangGraph flow & edge design
│   ├── dataset.md                         # Dataset guide & external corpora
│   ├── rag_and_vectordb.md                # ChromaDB collections, all-MiniLM-L6-v2 & zero-day loop
│   ├── api_and_usage.md                   # Setup, LLM integration, STT & checkpoint usage
│   └── evaluation_plan.md                 # Benchmarks, baselines, latency & adversarial testing
├── notebooks/
│   ├── VishDetect_Colab_Balanced_Training.ipynb  # Colab GPU training on dataset/train.jsonl & test.jsonl
│   └── VishDetect_Colab_Training.ipynb           # Colab GPU training notebook
├── paper/
│   ├── vishdetect_agentic_rag.tex         # Springer LNCS LaTeX research paper
│   └── vishdetect_agentic_rag.pdf         # Compiled PDF
├── scripts/
│   ├── train_distilbert.py                # Fine-tune DistilBERT or ALBERT locally
│   └── demo.py                            # End-to-end LangGraph + ChromaDB evaluation demo
├── src/vishdetect/
│   ├── config.py                          # Paths, model names, ensemble weights & thresholds
│   ├── data/dataset.py                    # JSONL loader, stratified split & ChromaDB ingestion
│   ├── rag/vector_store.py                # ChromaDB + all-MiniLM-L6-v2 vector store
│   ├── agents/
│   │   ├── stt_agent.py                   # faster-whisper streaming audio transcription
│   │   ├── fast_classifier.py             # DistilBERT + ALBERT weighted ensemble
│   │   └── reasoning_agent.py             # langchain-core RAG-grounded XAI analyst
│   └── graph/orchestrator.py              # LangGraph StateGraph orchestrator
├── .gitignore
└── requirements.txt
```

---

## Quick Start (Windows PowerShell)

### 1. Create & Activate Virtual Environment
```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train Models (Local CPU)
```powershell
python scripts/train_distilbert.py --model distilbert
python scripts/train_distilbert.py --model albert
```

### 3. Run the End-to-End Pipeline Demo
```powershell
python scripts/demo.py
```

---

## Documentation
* [System Architecture](docs/architecture.md)
* [Dataset Guide & Corpora](docs/dataset.md)
* [RAG & ChromaDB Vector Database](docs/rag_and_vectordb.md)
* [Usage & Integration Guide](docs/api_and_usage.md)
* [Evaluation & Benchmarking Plan](docs/evaluation_plan.md)
* [Data Sources](data/DATA_SOURCES.md)

---

## License
This project is licensed under the [MIT License](LICENSE). Note that external datasets (Kaggle and Hugging Face) and pre-trained models (`distilbert-base-uncased`, `albert-base-v2`, `all-MiniLM-L6-v2`, `faster-whisper`) remain subject to their respective upstream licenses.

