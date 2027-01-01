from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from .audio import list_alsa_capture_devices, list_sample_files
from .config import Settings
from .server import create_app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    defaults = Settings()
    p = argparse.ArgumentParser(
        prog="livetranslate",
        description="Local real-time multilingual smart Chinese subtitle server.",
    )
    p.add_argument("--host", default=defaults.host, help=f"Bind host (default: {defaults.host})")
    p.add_argument("--port", type=int, default=defaults.port, help=f"HTTP/WebSocket port (default: {defaults.port})")
    p.add_argument(
        "--source",
        default=defaults.initial_source,
        help="Initial audio source: auto | idle | alsa:<dev> | file:<path>",
    )
    p.add_argument("--file", default=None, help="Shortcut for --source file:<path>")
    p.add_argument("--loop", action="store_true", help="Loop file playback continuously")
    p.add_argument("--asr-threads", type=int, default=defaults.asr_threads, help=f"Threads for Parakeet/SenseVoice ASR (default: {defaults.asr_threads})")
    p.add_argument("--mt-threads", type=int, default=defaults.mt_threads, help=f"Decode threads for llama-server MT (default: {defaults.mt_threads})")
    p.add_argument("--mt-model", type=Path, default=None, help="Optional custom GGUF translation model path")
    p.add_argument("--vad-threshold", type=float, default=defaults.vad_threshold, help=f"VAD threshold (default: {defaults.vad_threshold})")
    p.add_argument("--min-silence", type=float, default=defaults.vad_min_silence_s, help=f"Min silence to split utterance (default: {defaults.vad_min_silence_s}s)")
    p.add_argument("--max-speech", type=float, default=defaults.vad_max_speech_s, help=f"Max utterance length before forced split (default: {defaults.vad_max_speech_s}s)")
    p.add_argument("--llama-port", type=int, default=defaults.llama_port, help=f"Internal llama-server port (default: {defaults.llama_port})")
    p.add_argument("--list-devices", action="store_true", help="List ALSA capture devices and local test samples, then exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    settings = Settings(
        host=args.host,
        port=args.port,
        asr_threads=args.asr_threads,
        mt_threads=args.mt_threads,
        vad_threshold=args.vad_threshold,
        vad_min_silence_s=args.min_silence,
        vad_max_speech_s=args.max_speech,
        llama_port=args.llama_port,
        mt_model_path=args.mt_model,
        initial_source=f"file:{args.file}" if args.file else args.source,
        loop_file=args.loop,
    )

    if args.list_devices:
        print("=== ALSA Capture Devices ===")
        devs = list_alsa_capture_devices()
        if not devs:
            print("  (none detected — check USB mic/sound card and `audio` group membership)")
        for d in devs:
            print(f"  alsa:{d.id}  ({d.label})")
        print("\n=== Local Sample Files ===")
        for s in list_sample_files(settings.root):
            print(f"  file:{s['path']}  ({s['label']})")
        sys.exit(0)

    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", access_log=False)
