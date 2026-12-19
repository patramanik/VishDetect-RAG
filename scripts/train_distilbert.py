"""Fine-tune DistilBERT (VishDetect core) on data/kaggle_vishing.jsonl."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vishdetect.config import SETTINGS  # noqa: E402
from vishdetect.data.dataset import VishingSample, load_dataset, stratified_split  # noqa: E402


LABEL2ID = {"genuine": 0, "vishing": 1}
ID2LABEL = {0: "genuine", 1: "vishing"}


class VishingTorchDataset(Dataset):
    """PyTorch Dataset wrapping VishingSample transcripts."""

    def __init__(self, samples: list[VishingSample], tokenizer, max_length: int = 256) -> None:
        self.encodings = tokenizer(
            [s.transcript for s in samples],
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        self.labels = [LABEL2ID[s.label] for s in samples]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def compute_metrics(eval_pred) -> dict[str, float]:
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    accuracy = (tp + tn) / max(1, len(labels))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


MODEL_REGISTRY = {
    "distilbert": (SETTINGS.classifier_model, SETTINGS.classifier_weights_dir),
    "albert": (SETTINGS.secondary_classifier_model, SETTINGS.secondary_classifier_weights_dir),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a lightweight VishDetect classifier.")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_REGISTRY.keys()),
        default="distilbert",
        help="Which model to fine-tune (distilbert or albert).",
    )
    cli_args = parser.parse_args()
    model_name, output_dir = MODEL_REGISTRY[cli_args.model]

    samples = load_dataset()
    train_samples, test_samples = stratified_split(samples, test_ratio=0.2, seed=42)
    print(f"[{cli_args.model}] Training on {len(train_samples)} samples, evaluating on {len(test_samples)} samples.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = VishingTorchDataset(train_samples, tokenizer, max_length=128)
    test_ds = VishingTorchDataset(test_samples, tokenizer, max_length=128)

    output_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print("Evaluation metrics:", metrics)

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved fine-tuned {cli_args.model} model to {output_dir}")


if __name__ == "__main__":
    main()
