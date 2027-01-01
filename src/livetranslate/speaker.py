from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from .config import Settings

log = logging.getLogger("livetranslate.speaker")

SPEAKER_LABELS: tuple[str, ...] = ("说话人 A", "说话人 B", "说话人 C", "说话人 D")


@dataclass
class _SpeakerSlot:
    slot_id: int
    embedding: np.ndarray
    last_seen: float


class SpeakerTracker:
    """Lightweight online speaker coloring using CAM++ embeddings (~80ms on CPU)."""

    MAX_SPEAKERS = len(SPEAKER_LABELS)
    EXPIRE_S = 90.0          # Recycle speaker colors after 90s silence / scene change
    MIN_AUDIO_S = 0.75       # Skip ultra-short interjections to avoid wrong color flips
    MIN_NEW_SPEAKER_S = 1.2  # Require >=1.2s before registering a brand-new speaker
    MAX_SLICE_S = 3.2        # Center 3.2s is enough for voiceprint and keeps latency ~80ms
    MATCH_THRESHOLD = 0.50
    SHORT_MATCH_THRESHOLD = 0.56
    EMA_UPDATE_THRESHOLD = 0.56

    def __init__(self, settings: Settings) -> None:
        self._extractor: sherpa_onnx.SpeakerEmbeddingExtractor | None = None
        self._slots: dict[int, _SpeakerSlot] = {}

        model_path = settings.speaker_model
        if not model_path.exists():
            log.info("Speaker model not found (%s); speaker coloring disabled.", model_path)
            return

        t0 = time.perf_counter()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(model_path),
            num_threads=settings.asr_threads,
            provider="cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        log.info(
            "Loaded speaker embedding model %s (dim=%d) in %.2fs",
            model_path.name,
            self._extractor.dim,
            time.perf_counter() - t0,
        )

    @property
    def enabled(self) -> bool:
        return self._extractor is not None

    def reset(self) -> None:
        self._slots.clear()

    def _extract(self, samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
        assert self._extractor is not None
        max_len = int(self.MAX_SLICE_S * sample_rate)
        if len(samples) > max_len:
            start = (len(samples) - max_len) // 2
            seg = samples[start : start + max_len]
        else:
            seg = samples

        t0 = time.perf_counter()
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate, seg)
        stream.input_finished()
        emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        if norm > 1e-8:
            emb = emb / norm
        return emb, (time.perf_counter() - t0) * 1000.0

    def identify(self, samples: np.ndarray, sample_rate: int) -> tuple[int | None, str, float]:
        """Return (speaker_slot_id, speaker_label, infer_ms) for a speech segment."""
        if self._extractor is None:
            return None, "", 0.0

        dur_s = len(samples) / sample_rate
        if dur_s < self.MIN_AUDIO_S:
            return None, "", 0.0

        emb, infer_ms = self._extract(samples, sample_rate)
        if float(np.linalg.norm(emb)) < 1e-6:
            return None, "", infer_ms

        now = time.monotonic()
        # Expire stale speakers so scene changes cleanly reuse the 4 colors
        expired = [sid for sid, slot in self._slots.items() if (now - slot.last_seen) > self.EXPIRE_S]
        for sid in expired:
            del self._slots[sid]

        best_slot: _SpeakerSlot | None = None
        best_sim = -1.0
        for slot in self._slots.values():
            sim = float(np.dot(slot.embedding, emb))
            if sim > best_sim:
                best_sim = sim
                best_slot = slot

        if dur_s < self.MIN_NEW_SPEAKER_S:
            if best_slot is not None and best_sim >= self.SHORT_MATCH_THRESHOLD:
                best_slot.last_seen = now
                return best_slot.slot_id, SPEAKER_LABELS[best_slot.slot_id], infer_ms
            return None, "", infer_ms

        if best_slot is not None and best_sim >= self.MATCH_THRESHOLD:
            best_slot.last_seen = now
            if best_sim >= self.EMA_UPDATE_THRESHOLD and dur_s >= 1.5:
                merged = 0.85 * best_slot.embedding + 0.15 * emb
                norm = float(np.linalg.norm(merged))
                if norm > 1e-8:
                    best_slot.embedding = merged / norm
            return best_slot.slot_id, SPEAKER_LABELS[best_slot.slot_id], infer_ms

        # Register a new active speaker in the first free slot (or evict least-recently-seen)
        free_slots = [i for i in range(self.MAX_SPEAKERS) if i not in self._slots]
        if free_slots:
            slot_id = free_slots[0]
        else:
            slot_id = min(self._slots.values(), key=lambda s: s.last_seen).slot_id

        self._slots[slot_id] = _SpeakerSlot(slot_id=slot_id, embedding=emb, last_seen=now)
        return slot_id, SPEAKER_LABELS[slot_id], infer_ms
