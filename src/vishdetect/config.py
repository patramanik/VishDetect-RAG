"""Central configuration for VishDetect-RAG: An Agentic Retrieval-Augmented Framework for Real-Time Voice Phishing Detection."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Runtime settings tuned for lightweight / edge deployment."""

    # Paths
    base_dir: Path = Path(__file__).resolve().parents[2]
    chroma_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2] / "data" / "chroma_db")

    # Lightweight Embedding Model (22M params, ~90MB, 384-dim, fast on CPU)
    # Aligns with MiniLM in the VishDetect paper.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Lightweight Transformer Classifiers (Top 2 in VishDetect paper: DistilBERT 98.9%, ALBERT 95.7%)
    classifier_model: str = "distilbert-base-uncased"
    classifier_weights_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "models" / "distilbert_vishdetect"
    )
    secondary_classifier_model: str = "albert-base-v2"
    secondary_classifier_weights_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "models" / "albert_vishdetect"
    )
    primary_model_weight: float = 0.65
    secondary_model_weight: float = 0.35

    # Streaming STT
    whisper_model_size: str = "tiny.en"

    # ChromaDB Collections
    scam_collection: str = "vishing_patterns"
    policy_collection: str = "institution_policies"

    # LangGraph Escalation Thresholds
    low_risk_threshold: float = 0.35
    high_risk_threshold: float = 0.80
    rag_top_k: int = 3


SETTINGS = Settings()

