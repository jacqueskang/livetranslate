from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from .config import Settings

log = logging.getLogger("livetranslate.asr")

LANG_LABELS: dict[str, str] = {
    "zh": "中文",
    "yue": "粤语",
    "fr": "法语",
    "en": "英语",
    "de": "德语",
    "es": "西班牙语",
    "it": "意大利语",
    "pt": "葡萄牙语",
    "nl": "荷兰语",
    "ru": "俄语",
    "ja": "日语",
    "ko": "韩语",
    "pl": "波兰语",
    "uk": "乌克兰语",
    "sv": "瑞典语",
    "da": "丹麦语",
    "fi": "芬兰语",
    "cs": "捷克语",
    "el": "希腊语",
    "hu": "匈牙利语",
    "ro": "罗马尼亚语",
    "bg": "保加利亚语",
    "hr": "克罗地亚语",
    "sk": "斯洛伐克语",
    "sl": "斯洛文尼亚语",
    "et": "爱沙尼亚语",
    "lt": "立陶宛语",
    "lv": "拉脱维亚语",
    "mt": "马耳他语",
}

SENSE_VOICE_LANGS = {"zh", "yue", "ja", "ko"}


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


class VadAsrEngine:
    """Silero VAD + Whisper-tiny LID + Parakeet v3 (EU) & SenseVoice (ZH/JA/KO/YUE) router."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._last_lang: str = "fr"
        t0 = time.perf_counter()

        if not settings.vad_model.exists():
            raise FileNotFoundError(f"VAD model not found: {settings.vad_model}")
        if not settings.parakeet_dir.exists():
            raise FileNotFoundError(f"Parakeet model dir not found: {settings.parakeet_dir}")

        self._vad_cfg = self._build_vad_config(settings)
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

        # Optional SenseVoice-Small INT8 for Chinese / Cantonese / Japanese / Korean
        self._sense_voice: sherpa_onnx.OfflineRecognizer | None = None
        sv_model = settings.sense_voice_dir / "model.int8.onnx"
        sv_tokens = settings.sense_voice_dir / "tokens.txt"
        if sv_model.exists() and sv_tokens.exists():
            self._sense_voice = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(sv_model),
                tokens=str(sv_tokens),
                num_threads=settings.asr_threads,
                language="auto",
                use_itn=True,
                provider="cpu",
            )

        # Warmup Parakeet with 0.5s silence
        silence = np.zeros(settings.sample_rate // 2, dtype=np.float32)
        s = self._parakeet.create_stream()
        s.accept_waveform(settings.sample_rate, silence)
        self._parakeet.decode_stream(s)

        log.info(
            "Loaded VAD + Parakeet v3%s%s (%d threads) in %.2fs",
            " + Whisper-tiny LID" if self._lid else "",
            " + SenseVoice INT8" if self._sense_voice else "",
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

    def _detect_language(self, samples: np.ndarray, dur_s: float) -> tuple[str, float]:
        if self._lid is None:
            return self._last_lang, 0.0
        # Very short interjections (<0.65s) can mislead LID; stick with previous confident language
        if dur_s < 0.65:
            return self._last_lang, 0.0
        t0 = time.perf_counter()
        stream = self._lid.create_stream()
        stream.accept_waveform(self.settings.sample_rate, samples)
        lang = (self._lid.compute(stream) or "").strip().lower()
        lid_ms = (time.perf_counter() - t0) * 1000.0
        if lang:
            self._last_lang = lang
        else:
            lang = self._last_lang
        return lang, lid_ms

    def _decode_samples(self, samples: np.ndarray) -> AsrSegment | None:
        dur_s = len(samples) / self.settings.sample_rate
        if dur_s < 0.15:
            return None

        lang, lid_ms = self._detect_language(samples, dur_s)

        t0 = time.perf_counter()
        if lang in SENSE_VOICE_LANGS and self._sense_voice is not None:
            stream = self._sense_voice.create_stream()
            stream.accept_waveform(self.settings.sample_rate, samples)
            self._sense_voice.decode_stream(stream)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            text = stream.result.text.strip()
            sv_lang = (stream.result.lang or "").strip().strip("<|>").lower()
            if sv_lang == "nospeech" or not text:
                return None
            # Whisper LID merges Cantonese into 'zh'; SenseVoice distinguishes '<|yue|>' vs '<|zh|>'
            if lang == "zh" and sv_lang == "yue":
                lang = "yue"
            needs_translation = lang != "zh"
        else:
            stream = self._parakeet.create_stream()
            stream.accept_waveform(self.settings.sample_rate, samples)
            self._parakeet.decode_stream(stream)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            text = stream.result.text.strip()
            if not text:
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

    def accept_chunk(self, chunk: np.ndarray) -> list[AsrSegment]:
        """Feed one VAD window (512 float32 samples) and return any finished ASR segments."""
        self._vad.accept_waveform(chunk)
        return self._drain_vad()

    def flush(self) -> list[AsrSegment]:
        """Flush buffered speech at end of stream."""
        self._vad.flush()
        return self._drain_vad()
