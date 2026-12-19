"""Streaming Speech-to-Text Agent using faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from vishdetect.config import SETTINGS


class StreamingSTTAgent:
    """Converts call audio files or chunks into timestamped transcript segments."""

    def __init__(self, model_size: str | None = None) -> None:
        self._model_size = model_size or SETTINGS.whisper_model_size
        self._model = None

    def _ensure_model(self) -> None:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self._model_size, device="cpu", compute_type="int8")

    def transcribe_file(self, audio_path: str | Path) -> Iterator[str]:
        """Yield transcript segments from an audio file."""
        self._ensure_model()
        segments, _ = self._model.transcribe(str(audio_path), vad_filter=True)
        for seg in segments:
            text = seg.text.strip()
            if text:
                yield text
