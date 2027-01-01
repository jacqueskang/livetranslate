import glob
import os
import resource
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf

MODEL_DIR = Path("/home/jkang/livetranslate/models/parakeet-tdt-0.6b-v3-int8")
VAD_MODEL = Path("/home/jkang/livetranslate/models/silero_vad.onnx")


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    samples, sr = sf.read(str(path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    return samples, sr


def create_recognizer(num_threads: int) -> sherpa_onnx.OfflineRecognizer:
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(MODEL_DIR / "encoder.int8.onnx"),
        decoder=str(MODEL_DIR / "decoder.int8.onnx"),
        joiner=str(MODEL_DIR / "joiner.int8.onnx"),
        tokens=str(MODEL_DIR / "tokens.txt"),
        num_threads=num_threads,
        provider="cpu",
        model_type="nemo_transducer",
        decoding_method="greedy_search",
    )


def bench_file(recognizer: sherpa_onnx.OfflineRecognizer, wav_path: Path) -> dict:
    samples, sr = load_wav(wav_path)
    duration = len(samples) / sr
    t0 = time.perf_counter()
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, samples)
    recognizer.decode_stream(stream)
    elapsed = time.perf_counter() - t0
    return {
        "file": wav_path.name,
        "duration_s": duration,
        "infer_s": elapsed,
        "rtf": elapsed / duration if duration > 0 else 0.0,
        "text": stream.result.text.strip(),
    }


def bench_vad_streaming(recognizer: sherpa_onnx.OfflineRecognizer, wav_path: Path) -> None:
    samples, sr = load_wav(wav_path)
    if sr != 16000:
        raise ValueError(f"VAD expects 16kHz audio, got {sr} for {wav_path}")
    duration = len(samples) / sr
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(VAD_MODEL)
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.5
    cfg.silero_vad.min_speech_duration = 0.25
    cfg.silero_vad.max_speech_duration = 6.0
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = 16000
    cfg.num_threads = 1

    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
    window = cfg.silero_vad.window_size
    segments = []
    t_total_vad = 0.0
    t_total_asr = 0.0

    for i in range(0, len(samples), window):
        chunk = samples[i : i + window]
        if len(chunk) < window:
            chunk = np.pad(chunk, (0, window - len(chunk)))
        tv0 = time.perf_counter()
        vad.accept_waveform(chunk)
        t_total_vad += time.perf_counter() - tv0
        while not vad.empty():
            seg = vad.front
            vad.pop()
            seg_samples = np.array(seg.samples, dtype=np.float32)
            seg_dur = len(seg_samples) / sr
            ta0 = time.perf_counter()
            stream = recognizer.create_stream()
            stream.accept_waveform(sr, seg_samples)
            recognizer.decode_stream(stream)
            ta = time.perf_counter() - ta0
            t_total_asr += ta
            segments.append((seg.start / sr, seg_dur, ta, stream.result.text.strip()))

    vad.flush()
    while not vad.empty():
        seg = vad.front
        vad.pop()
        seg_samples = np.array(seg.samples, dtype=np.float32)
        seg_dur = len(seg_samples) / sr
        ta0 = time.perf_counter()
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, seg_samples)
        recognizer.decode_stream(stream)
        ta = time.perf_counter() - ta0
        t_total_asr += ta
        segments.append((seg.start / sr, seg_dur, ta, stream.result.text.strip()))

    print(
        f"\n[VAD+ASR] {wav_path.name} ({duration:.2f}s) -> {len(segments)} segments | "
        f"VAD={t_total_vad*1000:.1f}ms, ASR={t_total_asr:.2f}s (overall RTF={(t_total_vad+t_total_asr)/duration:.3f})"
    )
    for idx, (start_s, seg_dur, ta, text) in enumerate(segments, 1):
        print(f"  #{idx} [{start_s:5.1f}s, dur={seg_dur:4.2f}s, infer={ta*1000:6.0f}ms, rtf={ta/seg_dur:.3f}]: {text}")


def main() -> None:
    wavs = [MODEL_DIR / "test_wavs" / "fr.wav"]
    sample_dir = Path("/home/jkang/livetranslate/benchmarks/samples")
    if sample_dir.exists():
        wavs.extend(sorted(sample_dir.glob("*.wav")))

    for threads in (2, 4):
        print(f"\n================ Parakeet-TDT-0.6B-v3 INT8 (threads={threads}) ================")
        t0 = time.perf_counter()
        rec = create_recognizer(threads)
        load_s = time.perf_counter() - t0
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print(f"Load time: {load_s:.2f}s | Peak RSS: {rss_mb:.0f} MB")

        # Warmup on first wav
        _ = bench_file(rec, wavs[0])

        for w in wavs:
            if not w.exists():
                continue
            res = bench_file(rec, w)
            print(
                f"  {res['file']:24s} | dur={res['duration_s']:5.2f}s | "
                f"infer={res['infer_s']*1000:6.0f}ms | RTF={res['rtf']:.3f}"
            )
            print(f"    TEXT: {res['text']}")

        if threads == 2 and len(wavs) > 1:
            for w in wavs[1:]:
                bench_vad_streaming(rec, w)


if __name__ == "__main__":
    main()
