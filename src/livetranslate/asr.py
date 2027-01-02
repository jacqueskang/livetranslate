from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from .config import Settings

log = logging.getLogger("livetranslate.asr")

LANG_LABELS: dict[str, str] = {
    "fr": "法语",
    "en": "英语",
    "zh": "中文",
}

ALLOWED_LANGS = set(LANG_LABELS.keys())
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
LATIN_WORD_RE = re.compile(r"[A-Za-z]{3,}")
PARAKEET_LOW_CONF_THRESHOLD = 0.72
PARAKEET_DROP_CONF_THRESHOLD = 0.50
FILLER_RE = re.compile(
    r"^(?:um+|uh+|uhm+|hmm+|hm+|mhm+|mm+|euh+|heu+|erm+)[\s.,!?…]*$",
    re.IGNORECASE,
)
ALPHA_RE = re.compile(r"[^A-Za-zÀ-ÿ0-9]+")
VALID_TWO_LETTER_WORDS = {"no", "ok", "hi", "si", "va", "ça", "ca", "go", "oh", "ah"}


def _is_asr_noise(text: str) -> bool:
    if not text or FILLER_RE.match(text):
        return True
    alpha = ALPHA_RE.sub("", text).lower()
    if len(alpha) <= 1:
        return True
    if len(alpha) == 2 and alpha not in VALID_TWO_LETTER_WORDS:
        return True
    return False


def format_lang_label(code: str) -> str:
    c = (code or "").lower().strip()
    if not c:
        return "自动"
    return LANG_LABELS.get(c, c.upper())


@dataclass
class AsrSegment:
    text: str
    lang: str
    lang_label: str
    audio_duration_s: float
    lid_ms: float
    infer_ms: float
    needs_translation: bool


@dataclass
class AsrPreview:
    text: str
    lang: str
    lang_label: str
    is_zh: bool


class VadAsrEngine:
    """TEN-VAD (or Silero fallback) + Whisper-tiny LID + Parakeet v3 / SenseVoice."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_lang: str = "fr"
        self._lid_checked_once: bool = False
        self._segments_since_lid: int = 0
        self._last_seg_mono: float = 0.0
        self._last_speech_mono: float = 0.0
        self._speech_chunks: int = 0
        self._speech_rms_ema: float = 0.0
        self._low_energy_streak: int = 0
        self._active_chunks: list[np.ndarray] = []
        self._in_buf: np.ndarray = np.empty(0, dtype=np.float32)

        t0 = time.perf_counter()

        # Prefer TEN-VAD (256-sample = 16ms frames, sharper pause detection) over Silero VAD (512-sample)
        self._use_ten_vad = settings.ten_vad_model.exists()
        if not self._use_ten_vad and not settings.vad_model.exists():
            raise FileNotFoundError(f"VAD model not found: {settings.ten_vad_model} or {settings.vad_model}")
        if not settings.parakeet_dir.exists():
            raise FileNotFoundError(f"Parakeet model dir not found: {settings.parakeet_dir}")

        self._vad_win: int = 256 if self._use_ten_vad else settings.vad_window_size
        self._overlap_chunks: int = max(1, int(0.35 * settings.sample_rate / self._vad_win))
        self._preview_min_chunks: int = max(1, int(1.5 * settings.sample_rate / self._vad_win))
        self._preview_interval_chunks: int = max(1, int(1.5 * settings.sample_rate / self._vad_win))
        self._last_preview_at_chunks: int = 0
        self._soft_max_chunks: int = max(
            1, int(settings.vad_soft_max_speech_s * settings.sample_rate / self._vad_win)
        )
        self._max_speech_chunks: int = max(
            self._soft_max_chunks + 1,
            int(settings.vad_max_speech_s * settings.sample_rate / self._vad_win),
        )

        self._vad_cfg = self._build_vad_config(settings, use_ten_vad=self._use_ten_vad)
        self._vad = sherpa_onnx.VoiceActivityDetector(self._vad_cfg, buffer_size_in_seconds=60)

        self._parakeet = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(settings.parakeet_dir / "encoder.int8.onnx"),
            decoder=str(settings.parakeet_dir / "decoder.int8.onnx"),
            joiner=str(settings.parakeet_dir / "joiner.int8.onnx"),
            tokens=str(settings.parakeet_dir / "tokens.txt"),
            num_threads=settings.asr_threads,
            provider="cpu",
            model_type="nemo_transducer",
            decoding_method="greedy_search",
        )

        # Optional Whisper-tiny Spoken Language Identification
        self._lid: sherpa_onnx.SpokenLanguageIdentification | None = None
        lid_enc = settings.lid_dir / "tiny-encoder.int8.onnx"
        lid_dec = settings.lid_dir / "tiny-decoder.int8.onnx"
        if lid_enc.exists() and lid_dec.exists():
            lid_cfg = sherpa_onnx.SpokenLanguageIdentificationConfig(
                whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
                    encoder=str(lid_enc),
                    decoder=str(lid_dec),
                    tail_paddings=1000,
                ),
                num_threads=settings.asr_threads,
                provider="cpu",
            )
            self._lid = sherpa_onnx.SpokenLanguageIdentification(lid_cfg)

        # Optional SenseVoice-Small INT8 dedicated to Chinese (Mandarin)
        self._sense_voice: sherpa_onnx.OfflineRecognizer | None = None
        sv_model = settings.sense_voice_dir / "model.int8.onnx"
        sv_tokens = settings.sense_voice_dir / "tokens.txt"
        if sv_model.exists() and sv_tokens.exists():
            self._sense_voice = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(sv_model),
                tokens=str(sv_tokens),
                num_threads=settings.asr_threads,
                language="zh",
                use_itn=True,
                provider="cpu",
            )

        # Warmup Parakeet with 0.5s silence
        silence = np.zeros(settings.sample_rate // 2, dtype=np.float32)
        s = self._parakeet.create_stream()
        s.accept_waveform(settings.sample_rate, silence)
        self._parakeet.decode_stream(s)

        log.info(
            "Loaded %s + Parakeet v3%s%s (%d threads) in %.2fs",
            "TEN-VAD" if self._use_ten_vad else "Silero-VAD",
            " + Whisper-tiny LID" if self._lid else "",
            " + SenseVoice INT8" if self._sense_voice else "",
            settings.asr_threads,
            time.perf_counter() - t0,
        )

    @staticmethod
    def _build_vad_config(settings: Settings, use_ten_vad: bool = False) -> sherpa_onnx.VadModelConfig:
        cfg = sherpa_onnx.VadModelConfig()
        if use_ten_vad:
            cfg.ten_vad.model = str(settings.ten_vad_model)
            cfg.ten_vad.threshold = settings.vad_threshold
            cfg.ten_vad.min_silence_duration = settings.vad_min_silence_s
            cfg.ten_vad.min_speech_duration = settings.vad_min_speech_s
            cfg.ten_vad.max_speech_duration = settings.vad_max_speech_s
            cfg.ten_vad.window_size = 256
        else:
            cfg.silero_vad.model = str(settings.vad_model)
            cfg.silero_vad.threshold = settings.vad_threshold
            cfg.silero_vad.min_silence_duration = settings.vad_min_silence_s
            cfg.silero_vad.min_speech_duration = settings.vad_min_speech_s
            cfg.silero_vad.max_speech_duration = settings.vad_max_speech_s
            cfg.silero_vad.window_size = settings.vad_window_size
        cfg.sample_rate = settings.sample_rate
        cfg.num_threads = 1
        return cfg

    def _reset_speech_tracking(self) -> None:
        self._speech_chunks = 0
        self._speech_rms_ema = 0.0
        self._low_energy_streak = 0
        self._active_chunks.clear()
        self._last_preview_at_chunks = 0

    def reset(self) -> None:
        while not self._vad.empty():
            self._vad.pop()
        self._vad.reset()
        self._reset_speech_tracking()
        self._in_buf = np.empty(0, dtype=np.float32)
        self._lid_checked_once = False
        self._segments_since_lid = 0

    @property
    def speech_duration_s(self) -> float:
        return self._speech_chunks * self._vad_win / self.settings.sample_rate

    @property
    def is_speech_active(self) -> bool:
        return self._speech_chunks > 0 or (
            self._last_speech_mono > 0.0 and (time.monotonic() - self._last_speech_mono) < 1.5
        )

    def _detect_language(
        self, samples: np.ndarray, dur_s: float, force: bool = False
    ) -> tuple[str, float, bool]:
        if self._lid is None:
            return self._last_lang, 0.0, False
        # Short interjections (<0.9s) can mislead LID; stick with previous confident language
        if dur_s < 0.9:
            return self._last_lang, 0.0, False

        now = time.monotonic()
        silence_gap_s = max(0.0, (now - self._last_seg_mono) - dur_s) if self._last_seg_mono > 0 else 999.0
        # In Chinese mode MT is completely idle, so checking LID on every >=0.9s segment costs
        # zero translation latency and guarantees instant ZH -> FR/EN switch on the very first sentence.
        need_lid = (
            force
            or not self._lid_checked_once
            or self._last_lang == "zh"
            or silence_gap_s >= 5.0
            or self._segments_since_lid >= 4
        )
        self._last_seg_mono = now
        if not need_lid:
            self._segments_since_lid += 1
            return self._last_lang, 0.0, False

        t0 = time.perf_counter()
        stream = self._lid.create_stream()
        stream.accept_waveform(self.settings.sample_rate, samples)
        lang = (self._lid.compute(stream) or "").strip().lower()
        lid_ms = (time.perf_counter() - t0) * 1000.0
        self._lid_checked_once = True
        self._segments_since_lid = 0
        # Restrict strictly to French / English / Chinese to avoid noisy TV misdetections
        if lang not in ALLOWED_LANGS:
            return self._last_lang, lid_ms, True
        # Require at least 1.1s before switching between Chinese and French/English
        if dur_s < 1.1 and (lang == "zh") != (self._last_lang == "zh"):
            return self._last_lang, lid_ms, True
        self._last_lang = lang
        return lang, lid_ms, True

    def _run_parakeet(self, samples: np.ndarray) -> tuple[str, float | None, float]:
        t0 = time.perf_counter()
        stream = self._parakeet.create_stream()
        stream.accept_waveform(self.settings.sample_rate, samples)
        self._parakeet.decode_stream(stream)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        res = stream.result
        text = res.text.strip()
        lp = res.ys_log_probs
        mean_p = float(np.mean(np.exp(lp))) if lp else None
        return text, mean_p, infer_ms

    def _run_sense_voice(self, samples: np.ndarray) -> tuple[str, str, float]:
        assert self._sense_voice is not None
        t0 = time.perf_counter()
        stream = self._sense_voice.create_stream()
        stream.accept_waveform(self.settings.sample_rate, samples)
        self._sense_voice.decode_stream(stream)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        text = stream.result.text.strip()
        sv_lang = (stream.result.lang or "").strip().strip("<|>").lower()
        return text, sv_lang, infer_ms

    def _decode_samples(self, samples: np.ndarray) -> AsrSegment | None:
        dur_s = len(samples) / self.settings.sample_rate
        if dur_s < 0.15:
            return None

        lang, lid_ms, lid_ran = self._detect_language(samples, dur_s)

        if lang == "zh" and self._sense_voice is not None:
            text, sv_lang, infer_ms = self._run_sense_voice(samples)
            # If cached 'zh' produces non-Chinese or Latin gibberish, immediately re-check LID and rescue
            suspicious_non_zh = (
                not lid_ran
                and dur_s >= 1.0
                and sv_lang != "nospeech"
                and (sv_lang != "zh" or not CJK_RE.search(text) or bool(LATIN_WORD_RE.search(text)))
            )
            if suspicious_non_zh:
                lang2, lid_ms2, _ = self._detect_language(samples, dur_s, force=True)
                lid_ms += lid_ms2
                if lang2 != "zh":
                    log.info("[LID rescue] SenseVoice suspicious (sv=%s, %r) -> switching to %s", sv_lang, text[:30], lang2)
                    text, mean_p, pk_ms = self._run_parakeet(samples)
                    infer_ms += pk_ms
                    if _is_asr_noise(text) or (mean_p is not None and mean_p < PARAKEET_DROP_CONF_THRESHOLD):
                        return None
                    return AsrSegment(
                        text=text,
                        lang=lang2,
                        lang_label=format_lang_label(lang2),
                        audio_duration_s=dur_s,
                        lid_ms=lid_ms,
                        infer_ms=infer_ms,
                        needs_translation=True,
                    )

            if sv_lang == "nospeech" or not text or not CJK_RE.search(text):
                return None
            needs_translation = False
        else:
            text, mean_p, infer_ms = self._run_parakeet(samples)
            # Low Parakeet token confidence (<0.72) signals language switch (e.g. sudden Chinese) or heavy noise
            if mean_p is not None and mean_p < PARAKEET_LOW_CONF_THRESHOLD and dur_s >= 1.0:
                if not lid_ran:
                    lang2, lid_ms2, _ = self._detect_language(samples, dur_s, force=True)
                    lid_ms += lid_ms2
                    if lang2 == "zh" and self._sense_voice is not None:
                        log.info("[LID rescue] Low Parakeet conf=%.2f (%r) -> switching to zh", mean_p, text[:30])
                        text, sv_lang, sv_ms = self._run_sense_voice(samples)
                        infer_ms += sv_ms
                        if sv_lang == "nospeech" or not text or not CJK_RE.search(text):
                            return None
                        return AsrSegment(
                            text=text,
                            lang="zh",
                            lang_label=format_lang_label("zh"),
                            audio_duration_s=dur_s,
                            lid_ms=lid_ms,
                            infer_ms=infer_ms,
                            needs_translation=False,
                        )
                if mean_p < PARAKEET_DROP_CONF_THRESHOLD:
                    log.debug("Dropping ultra-low-confidence Parakeet output (conf=%.2f): %r", mean_p, text[:40])
                    return None
            if _is_asr_noise(text):
                return None
            needs_translation = True

        return AsrSegment(
            text=text,
            lang=lang,
            lang_label=format_lang_label(lang),
            audio_duration_s=dur_s,
            lid_ms=lid_ms,
            infer_ms=infer_ms,
            needs_translation=needs_translation,
        )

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

    def _decode_preview(self) -> AsrPreview | None:
        # Only run live preview for direct Chinese (MT is idle so preview is virtually free);
        # for French/English, avoid re-running Parakeet mid-utterance so Qwen3.5-2B gets full CPU.
        if not self._active_chunks or self._last_lang != "zh" or self._sense_voice is None:
            return None
        samples = np.concatenate(self._active_chunks)
        stream = self._sense_voice.create_stream()
        stream.accept_waveform(self.settings.sample_rate, samples)
        self._sense_voice.decode_stream(stream)
        text = stream.result.text.strip()
        sv_lang = (stream.result.lang or "").strip().strip("<|>").lower()
        if sv_lang == "nospeech" or not text or not CJK_RE.search(text):
            return None
        return AsrPreview(text=text, lang="zh", lang_label=format_lang_label("zh"), is_zh=True)

    def _accept_vad_frame(
        self, frame: np.ndarray, allow_preview: bool = False
    ) -> tuple[list[AsrSegment], AsrPreview | None]:
        """Feed one exact VAD frame (256 for TEN-VAD, 512 for Silero)."""
        self._vad.accept_waveform(frame)
        if self._vad.is_speech_detected():
            self._last_speech_mono = time.monotonic()
            self._speech_chunks += 1
            self._active_chunks.append(frame)
            if len(self._active_chunks) > self._max_speech_chunks + 16:
                self._active_chunks = self._active_chunks[-self._max_speech_chunks :]
            rms = float(np.sqrt(np.mean(frame * frame)))
            if self._speech_rms_ema == 0.0:
                self._speech_rms_ema = rms
            elif rms >= self._speech_rms_ema * 0.45:
                self._speech_rms_ema = 0.90 * self._speech_rms_ema + 0.10 * rms
            if self._speech_rms_ema > 0.0 and rms < self._speech_rms_ema * 0.42:
                self._low_energy_streak += 1
            else:
                self._low_energy_streak = 0
        else:
            self._reset_speech_tracking()

        out = self._drain_vad()
        if out:
            self._reset_speech_tracking()
            return out, None

        # Smart breath-valley split between 3.8s and 6.2s with 0.35s tail overlap
        # so forced splits never drop boundary syllables.
        min_valley_frames = 4 if self._vad_win == 256 else 2  # ~64ms dip
        should_soft_split = (
            self._speech_chunks >= self._soft_max_chunks and self._low_energy_streak >= min_valley_frames
        )
        should_hard_split = self._speech_chunks >= self._max_speech_chunks
        if should_soft_split or should_hard_split:
            overlap = self._active_chunks[-self._overlap_chunks :] if self._active_chunks else []
            self._vad.flush()
            out = self._drain_vad()
            self._vad.reset()
            self._reset_speech_tracking()
            for ov in overlap:
                self._vad.accept_waveform(ov)
            return out, None

        # Periodic incremental ASR preview while speaking (skipped when MT queue is busy)
        preview: AsrPreview | None = None
        if (
            allow_preview
            and self._speech_chunks >= self._preview_min_chunks
            and (self._speech_chunks - self._last_preview_at_chunks) >= self._preview_interval_chunks
        ):
            self._last_preview_at_chunks = self._speech_chunks
            preview = self._decode_preview()
        return out, preview

    def accept_chunk(
        self, chunk: np.ndarray, allow_preview: bool = False
    ) -> tuple[list[AsrSegment], AsrPreview | None]:
        """Feed one audio chunk (512 float32 samples); slice to VAD window and run ASR."""
        self._in_buf = np.concatenate([self._in_buf, chunk]) if len(self._in_buf) else chunk

        all_segs: list[AsrSegment] = []
        last_preview: AsrPreview | None = None
        while len(self._in_buf) >= self._vad_win:
            frame = self._in_buf[: self._vad_win]
            self._in_buf = self._in_buf[self._vad_win :]
            segs, prev = self._accept_vad_frame(frame, allow_preview=allow_preview)
            if segs:
                all_segs.extend(segs)
                last_preview = None
            elif prev is not None:
                last_preview = prev
        return all_segs, last_preview

    def flush(self) -> list[AsrSegment]:
        """Flush buffered speech at end of stream."""
        while len(self._in_buf) >= self._vad_win:
            frame = self._in_buf[: self._vad_win]
            self._in_buf = self._in_buf[self._vad_win :]
            self._vad.accept_waveform(frame)
        self._in_buf = np.empty(0, dtype=np.float32)
        self._vad.flush()
        self._reset_speech_tracking()
        return self._drain_vad()
