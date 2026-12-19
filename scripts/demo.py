"""End-to-end demo running held-out Kaggle test calls through LangGraph + ChromaDB RAG."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly without editable install
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vishdetect.data.dataset import load_dataset, stratified_split  # noqa: E402
from vishdetect.graph.orchestrator import build_vishdetect_graph  # noqa: E402


def main() -> None:
    samples = load_dataset()
    _, test_samples = stratified_split(samples, test_ratio=0.2, seed=42)

    vishing_test = [s for s in test_samples if s.label == "vishing"][:3]
    genuine_test = [s for s in test_samples if s.label == "genuine"][:3]
    eval_slice = vishing_test + genuine_test

    graph = build_vishdetect_graph()
    for sample in eval_slice:
        result = graph.invoke({"transcript": sample.transcript})
        print(f"\n=== {sample.id} (ground_truth={sample.label}) ===")
        print(f"Transcript: {sample.transcript[:140]}...")
        print(f"Backend   : {result['classifier_backend']}")
        print(f"Fast Risk : {result['fast_risk']} -> Final Risk: {result['final_risk']}")
        print(f"Verdict   : {result['verdict']} | Action: {result['action']}")
        print(f"XAI       : {result['explanation']}")


if __name__ == "__main__":
    main()
