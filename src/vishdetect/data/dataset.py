"""Load the VishDetect JSONL dataset and ingest confirmed examples into ChromaDB."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random

from vishdetect.config import SETTINGS
from vishdetect.rag.vector_store import VishingVectorStore


@dataclass(frozen=True)
class VishingSample:
    """Single labeled call transcript sample."""

    id: str
    category: str
    label: str  # "vishing" | "genuine"
    tactic: str
    transcript: str


COMBINED_DATASET_PATH = SETTINGS.base_dir / "dataset" / "combined_vishing.jsonl"
KAGGLE_DATASET_PATH = SETTINGS.base_dir / "data" / "kaggle_vishing.jsonl"
DEFAULT_DATASET_PATH = COMBINED_DATASET_PATH if COMBINED_DATASET_PATH.exists() else KAGGLE_DATASET_PATH


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[VishingSample]:
    """Load samples from a JSONL file."""
    samples: list[VishingSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            samples.append(
                VishingSample(
                    id=row["id"],
                    category=row["category"],
                    label=row["label"],
                    tactic=row.get("tactic", "none"),
                    transcript=row["transcript"],
                )
            )
    return samples


def stratified_split(
    samples: list[VishingSample],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[VishingSample], list[VishingSample]]:
    """Split samples into train and test sets preserving category balance."""
    rng = random.Random(seed)
    by_category: dict[str, list[VishingSample]] = defaultdict(list)
    for sample in samples:
        by_category[sample.category].append(sample)

    train: list[VishingSample] = []
    test: list[VishingSample] = []
    for group in by_category.values():
        items = list(group)
        rng.shuffle(items)
        n_test = max(1, round(len(items) * test_ratio))
        test.extend(items[:n_test])
        train.extend(items[n_test:])

    return train, test


def ingest_into_chromadb(
    samples: list[VishingSample],
    store: VishingVectorStore | None = None,
) -> int:
    """Index training samples into ChromaDB for RAG retrieval."""
    target_store = store or VishingVectorStore()
    target_store.seed_defaults()
    for sample in samples:
        target_store.add_confirmed_pattern(
            pattern_id=sample.id,
            transcript=sample.transcript,
            category=sample.category,
            label=sample.label,
            tactic=sample.tactic,
        )
    return len(samples)
