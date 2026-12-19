"""Fast Classifier Agent: Two-model ensemble (DistilBERT + ALBERT) with heuristic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from vishdetect.config import SETTINGS


@dataclass(frozen=True)
class FastClassification:
    """Output from the lightweight transformer classifier."""

    risk_score: float  # 0.0 (genuine) -> 1.0 (vishing)
    predicted_category: str
    backend: str


_HIGH_RISK_PATTERNS: list[tuple[str, str, float]] = [
    (r"\b(otp|one[- ]time password|pin|cvv|passcode)\b", "Financial", 0.35),
    (r"\b(anydesk|teamviewer|remote access|screen share)\b", "Scams & Services", 0.40),
    (r"\b(gift card|crypto|bitcoin|wire transfer|western union)\b", "Financial", 0.35),
    (r"\b(arrest warrant|lawsuit|suspended|frozen|unauthorized)\b", "Scams & Services", 0.25),
    (r"\b(urgent|immediately|within \d+ hours|do not tell|keep this between us)\b", "Scams & Services", 0.20),
]

_BENIGN_PATTERNS: list[str] = [
    r"\b(appointment|checkup|reschedule|clinic|calendar)\b",
    r"\b(no payment.*required|order has shipped|tracking number)\b",
]


class FastClassifierAgent:
    """Runs a weighted ensemble of fine-tuned DistilBERT + ALBERT (or single/heuristic fallback)."""

    def __init__(self) -> None:
        self._models: list[tuple[str, float, object]] = []
        candidates = [
            ("distilbert", SETTINGS.primary_model_weight, SETTINGS.classifier_weights_dir),
            ("albert", SETTINGS.secondary_model_weight, SETTINGS.secondary_classifier_weights_dir),
        ]
        for name, weight, weights_dir in candidates:
            pipe = self._load_pipeline(weights_dir)
            if pipe is not None:
                self._models.append((name, weight, pipe))

    @staticmethod
    def _load_pipeline(weights_dir: Path):
        if not (weights_dir.exists() and any(weights_dir.iterdir())):
            return None
        from transformers import pipeline

        return pipeline(
            "text-classification",
            model=str(weights_dir),
            tokenizer=str(weights_dir),
            device=-1,  # CPU for lightweight/edge deployment
        )

    @staticmethod
    def _score_pipeline(pipe, text: str) -> tuple[float, str]:
        result = pipe(text, truncation=True, max_length=256)[0]
        label = str(result["label"])
        score = float(result["score"])
        is_vishing = label.lower() in {"vishing", "scams & services", "label_1"}
        risk_score = score if is_vishing else (1.0 - score)
        return round(risk_score, 4), label

    def classify(self, text: str) -> FastClassification:
        """Score a transcript chunk using all loaded lightweight transformer models."""
        if not self._models:
            return self._heuristic_classify(text)

        total_weight = sum(weight for _, weight, _ in self._models)
        weighted_risk = 0.0
        primary_label = "genuine"
        names: list[str] = []

        for idx, (name, weight, pipe) in enumerate(self._models):
            risk, label = self._score_pipeline(pipe, text)
            weighted_risk += (weight / total_weight) * risk
            names.append(name)
            if idx == 0:
                primary_label = label

        final_risk = round(weighted_risk, 4)
        if len(names) == 1:
            backend = f"{names[0]}-finetuned"
        else:
            backend = f"ensemble({'+'.join(names)})"
            primary_label = "vishing" if final_risk >= 0.5 else "genuine"

        return FastClassification(
            risk_score=final_risk,
            predicted_category=primary_label,
            backend=backend,
        )

    @staticmethod
    def _heuristic_classify(text: str) -> FastClassification:
        lower = text.lower()
        score = 0.15
        category = "Customer/Business Services"

        for pattern, cat, weight in _HIGH_RISK_PATTERNS:
            if re.search(pattern, lower):
                score += weight
                category = cat

        for pattern in _BENIGN_PATTERNS:
            if re.search(pattern, lower):
                score -= 0.15
                if category == "Customer/Business Services":
                    category = "Appointments/Events"

        clamped = max(0.05, min(0.98, round(score, 4)))
        return FastClassification(
            risk_score=clamped,
            predicted_category=category,
            backend="heuristic-fallback",
        )
