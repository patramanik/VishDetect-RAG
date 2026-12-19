# Evaluation & Benchmarking Plan

This plan directly addresses the evaluation gaps identified in the **VishDetect** paper (*Patra et al.*) so the production system is rigorously validated.

## 1. Dataset & Cross-Validation
* Expand beyond the paper's 1,093 samples by combining:
  * VishDetect's 5 categories (`Appointments/Events`, `Customer/Business Services`, `Financial`, `Scams & Services`, `Romance/Personal`) with explicit `vishing` vs. `genuine` binary labels.
  * Public scam/phishing call transcripts and synthetic adversarial LLM dialogues.
* Report **5-fold stratified cross-validation** with per-class Precision, Recall, F1, and confusion matrices.

## 2. Baseline Comparisons
Compare **DistilBERT** against:
* **Lightweight Transformers**: `ALBERT`, `MobileBERT`, `TinyBERT`
* **Classical ML Baseline**: TF-IDF + Logistic Regression / Linear SVM
* **Zero-Day Ablation**: DistilBERT alone vs. **DistilBERT + ChromaDB RAG** on *unseen* scam templates held out from training.

## 3. Edge / Resource-Constrained Benchmarks
Measure on target CPU hardware (no GPU):
* **STT Latency**: `faster-whisper` (`tiny.en`, `int8`) real-time factor (RTF).
* **Classifier Latency**: `FastClassifierAgent` p50 / p95 ms per 256-token window (before and after ONNX INT8 quantization).
* **RAG Retrieval Latency**: ChromaDB + `all-MiniLM-L6-v2` query time (ms) at 1k, 10k, and 100k indexed patterns.
* **Memory Footprint**: Peak RSS (MB) for the full process.

## 4. Audio & Adversarial Robustness
* **WER Sensitivity**: Evaluate detection F1 under noisy audio / accented speech transcribed by Whisper.
* **Adversarial Red-Teaming**: Test multi-turn LLM-generated vishing scripts that avoid obvious scam keywords (semantic obfuscation) to verify that the **RAG Reasoning Agent** catches escalating social-engineering intent.
