from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from .config import Settings

log = logging.getLogger("livetranslate.asr")


@dataclass
class AsrSegment:
    text: str
    audio_duration_s: float
    infer_ms: float


class VadAsrEngine:
    """Silero VAD + Parakeet-TDT-0.6B-v3 INT8 speech recognition engine."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        t0 = time.perf_counter()

        if not settings.vad_model.exists():
            raise FileNotFoundError(f"VAD model not found: {settings.vad_model}")
        if not settings.parakeet_dir.exists():
            raise FileNotFoundError(f"Parakeet model dir not found: {settings.parakeet_dir}")

        self._vad_cfg = self._build_vad_config(settings)
        self._vad = sherpa_onnx.VoiceActivityDetector(self._vad_cfg, buffer_size_in_seconds=60)

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(settings.parakeet_dir / "encoder.int8.onnx"),
            decoder=str(settings.parakeet_dir / "decoder.int8.onnx"),
            joiner=str(settings.parakeet_dir / "joiner.int8.onnx"),
            tokens=str(settings.parakeet_dir / "tokens.txt"),
            num_threads=settings.asr_threads,
            provider="cpu",
            model_type="nemo_transducer",
            decoding_method="greedy_search",
        )
        # Small warmup with 0.5s silence so first real sentence doesn't pay JIT overhead
        self._decode_samples(np.zeros(settings.sample_rate // 2, dtype=np.float32))
        log.info(
            "Loaded Silero VAD + Parakeet v3 INT8 (%d threads) in %.2fs",
            settings.asr_threads,
            time.perf_counter() - t0,
        )

    @staticmethod
    def _build_vad_config(settings: Settings) -> sherpa_onnx.VadModelConfig:
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(settings.vad_model)
        cfg.silero_vad.threshold = settings.vad_threshold
        cfg.silero_vad.min_silence_duration = settings.vad_min_silence_s
        cfg.silero_vad.min_speech_duration = settings.vad_min_speech_s
        cfg.silero_vad.max_speech_duration = settings.vad_max_speech_s
        cfg.silero_vad.window_size = settings.vad_window_size
        cfg.sample_rate = settings.sample_rate
        cfg.num_threads = 1
        return cfg

    def reset(self) -> None:
        while not self._vad.empty():
            self._vad.pop()
        self._vad.reset()

    def _decode_samples(self, samples: np.ndarray) -> AsrSegment | None:
        dur_s = len(samples) / self.settings.sample_rate
        if dur_s < 0.15:
            return None
        t0 = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.settings.sample_rate, samples)
        self._recognizer.decode_stream(stream)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        text = stream.result.text.strip()
        if not text:
            return None
        return AsrSegment(text=text, audio_duration_s=dur_s, infer_ms=infer_ms)

    def _drain_vad(self) -> list[AsrSegment]:
        out: list[AsrSegment] = []
        while not self._vad.empty():
            seg = self._vad.front
            samples = np.array(seg.samples, dtype=np.float32, copy=True)
            self._vad.pop()
            res = self._decode_samples(samples)
            if res is not None:
                out.append(res)
        return out

    def accept_chunk(self, chunk: np.ndarray) -> list[AsrSegment]:
        """Feed one VAD window (512 float32 samples) and return any finished ASR segments."""
        self._vad.accept_waveform(chunk)
        return self._drain_vad()

    def flush(self) -> list[AsrSegment]:
        """Flush buffered speech at end of stream."""
        self._vad.flush()
        return self._drain_vad()
