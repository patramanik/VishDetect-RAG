# Dataset Guide & Recommended Corpora

## 1. Active Dataset
The project uses [`data/kaggle_vishing.jsonl`](../data/kaggle_vishing.jsonl), normalized from the real Kaggle **Scam and Non-Scam Call Conversation Dataset** (`teeconnie/scam-and-non-scam-call-conversation-dataset`):
* **Total**: 800 balanced call transcripts (`400` `vishing` + `400` `genuine`)
* **Provenance**: See [`data/DATA_SOURCES.md`](../data/DATA_SOURCES.md)

Load, split (80/20 stratified), and ingest into ChromaDB using [`dataset.py`](../src/vishdetect/data/dataset.py):
```python
from vishdetect.data.dataset import load_dataset, stratified_split, ingest_into_chromadb

samples = load_dataset()
train, test = stratified_split(samples, test_ratio=0.2)
ingest_into_chromadb(train)
```

---

## 2. Additional Public Corpora for Scaling & Audio Testing

| Dataset | Modality | Best Use in VishDetect |
| :--- | :--- | :--- |
| **KorCCVi (Korean Call Center Vishing)** *(translated / English-adapted)* | Call transcripts | Real-world multi-turn vishing scripts (authority, bank, prosecutor impersonation). |
| **Mendeley Phishing & Smishing / UCI SMS Spam** | Text | High-volume benign vs. deceptive message pre-training for DistilBERT / ALBERT. |
| **Synthetic LLM Vishing Dialogues** *(ViKing / Talking-Like-a-Phisher style)* | Multi-turn text | Adversarial red-teaming and zero-day scam templates for ChromaDB RAG. |
| **ASVspoof 2019 / 2021** | Audio | Training/evaluating deepfake voice screening against AI-cloned voices. |
| **Mozilla Common Voice / LibriSpeech** | Audio | Testing `StreamingSTTAgent` (`faster-whisper`) under diverse accents and background noise. |
