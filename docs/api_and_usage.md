# Usage & Integration Guide

## 1. Environment Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Run the Demo
Runs three sample call transcripts (benign clinic reminder, bank OTP vishing, ambiguous tech-support call) through the LangGraph + ChromaDB pipeline:
```powershell
python scripts/demo.py
```

## 3. Using an LLM with `langchain-core`
By default, `build_vishdetect_graph()` runs `RAGReasoningAgent` in deterministic offline mode. To enable an LLM (e.g., OpenAI or a local Ollama/OpenAI-compatible endpoint) for natural-language XAI explanations:

```python
from langchain_openai import ChatOpenAI
from vishdetect.graph.orchestrator import build_vishdetect_graph

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
graph = build_vishdetect_graph(llm=llm)

result = graph.invoke({"transcript": "Please read back the 6-digit OTP sent to your phone."})
print(result["verdict"], result["action"], result["explanation"])
```

## 4. Transcribing Audio Files with `StreamingSTTAgent`
```python
from vishdetect.agents.stt_agent import StreamingSTTAgent
from vishdetect.graph.orchestrator import build_vishdetect_graph

stt = StreamingSTTAgent()
graph = build_vishdetect_graph()

buffer = []
for segment in stt.transcribe_file("sample_call.wav"):
    buffer.append(segment)
    state = graph.invoke({"transcript": " ".join(buffer[-5:])})
    print(state["verdict"], state["action"], state["final_risk"])
```

## 5. Plugging in Fine-Tuned DistilBERT Weights
Place your Hugging Face fine-tuned `DistilBERT` checkpoint (`config.json`, `model.safetensors`/`pytorch_model.bin`, tokenizer files) in:
```text
d:\VishDetect\models\distilbert_vishdetect\
```
`FastClassifierAgent` automatically detects and loads it on startup instead of the heuristic fallback.
