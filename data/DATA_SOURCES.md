# Data Sources

## 1. Kaggle Scam and Non-Scam Call Conversation Dataset
* **Dataset Name**: Scam and Non-Scam Call Conversation Dataset
* **Kaggle Slug**: `teeconnie/scam-and-non-scam-call-conversation-dataset`
* **Source URL**: https://www.kaggle.com/datasets/teeconnie/scam-and-non-scam-call-conversation-dataset
* **Local File**: [`data/kaggle_vishing.jsonl`](kaggle_vishing.jsonl) (**800** samples: 400 `vishing`, 400 `genuine`)

## 2. Hugging Face `BothBosu/scam-dialogue`
* **Dataset Name**: Multi-turn Phone Scam Dialogue Dataset
* **Hugging Face Repo**: `BothBosu/scam-dialogue`
* **Source URL**: https://huggingface.co/datasets/BothBosu/scam-dialogue

## 3. Hugging Face `ucirvine/sms_spam`
* **Dataset Name**: UCI SMS Spam Collection
* **Hugging Face Repo**: `ucirvine/sms_spam`
* **Source URL**: https://huggingface.co/datasets/ucirvine/sms_spam

## 4. Cleaned & Balanced Fine-Tuning Corpus (50/50 Split)
* **Cleaning Applied**: Normalized whitespace, removed transcripts shorter than 15 characters, deduplicated exact texts (case-insensitive), and balanced `genuine` samples to match `vishing` (prioritizing call transcripts from Kaggle + `BothBosu/scam-dialogue`, then `ucirvine/sms_spam`).
* **Full Balanced Corpus**: [`dataset/combined_vishing.jsonl`](../dataset/combined_vishing.jsonl) — **3,668** samples (`vishing`: 1,834, `genuine`: 1,834)
* **Fine-Tuning Splits (80/20 Stratified)**:
  * [`dataset/train.jsonl`](../dataset/train.jsonl) — **2,934** samples (`vishing`: 1,467, `genuine`: 1,467)
  * [`dataset/test.jsonl`](../dataset/test.jsonl) — **734** samples (`vishing`: 367, `genuine`: 367)
* **Schema**: `id`, `category`, `label`, `tactic`, `transcript`
