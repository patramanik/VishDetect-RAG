# RAG & ChromaDB Vector Database Guide

## Why RAG + ChromaDB?
Static classifiers (such as standalone DistilBERT) struggle with **zero-day vishing scripts** and **adversarial LLM-generated phishing** without frequent retraining. By pairing the fast classifier with **ChromaDB**, the system can:
1. Retrieve semantically similar historical scam transcripts in milliseconds.
2. Ground alerts in official anti-fraud policies (Explainable AI).
3. Ingest newly confirmed scam patterns immediately without retraining the transformer.

## Embedding Model Selection
* **Selected Model**: `sentence-transformers/all-MiniLM-L6-v2`
* **Why**: ~22M parameters (~90 MB), 384-dimensional embeddings, fast CPU inference, and directly aligned with the MiniLM architecture highlighted in Section 3 of the VishDetect paper.
* **Alternative**: `BAAI/bge-small-en-v1.5` (~33M params, 384-dim) can be swapped in `Settings.embedding_model` in [`config.py`](../src/vishdetect/config.py) if higher retrieval accuracy is preferred over minimal RAM/CPU usage.

## ChromaDB Collections
Managed by `VishingVectorStore` in [`vector_store.py`](../src/vishdetect/rag/vector_store.py) using `chromadb.PersistentClient` (`hnsw:space = cosine`):

1. **`vishing_patterns`**
   * Stores labeled call snippets across VishDetect's 5 categories:
     * `Appointments/Events` (benign)
     * `Customer/Business Services` (benign)
     * `Financial` (e.g., OTP/wire scams)
     * `Scams & Services` (e.g., tech-support remote access, tax authority threats)
     * `Romance/Personal` (e.g., emergency wire requests)
   * Metadata fields: `category`, `label` (`vishing` | `genuine`), `tactic`.

2. **`institution_policies`**
   * Stores ground-truth anti-fraud rules (e.g., *"Financial institutions never ask callers to read back OTPs, PINs, or CVVs"*).
   * Used by `RAGReasoningAgent` to explain *why* a call violates legitimate support behavior.

## Zero-Day Continuous Feedback Loop
When a new vishing call is confirmed, add it to ChromaDB immediately:

```python
from vishdetect.rag.vector_store import VishingVectorStore

store = VishingVectorStore()
store.add_confirmed_pattern(
    pattern_id="scam_new_2026_01",
    transcript="Your parcel is held at customs; pay the clearance fee via gift card.",
    category="Scams & Services",
    label="vishing",
    tactic="urgency+giftcard",
)
```
