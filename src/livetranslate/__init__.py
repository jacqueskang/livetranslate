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
    p = argparse.ArgumentParser(
        prog="livetranslate",
        description="Local real-time multilingual smart Chinese subtitle server.",
    )
    p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8000, help="HTTP/WebSocket port (default: 8000)")
    p.add_argument(
        "--source",
        default="auto",
        help="Initial audio source: auto | idle | alsa:<dev> | file:<path>",
    )
    p.add_argument("--file", default=None, help="Shortcut for --source file:<path>")
    p.add_argument("--loop", action="store_true", help="Loop file playback continuously")
    p.add_argument("--asr-threads", type=int, default=2, help="Threads for Parakeet/SenseVoice ASR (default: 2)")
    p.add_argument("--mt-threads", type=int, default=2, help="Decode threads for llama-server MT (default: 2)")
    p.add_argument("--mt-model", type=Path, default=None, help="Optional custom GGUF translation model path")
    p.add_argument("--vad-threshold", type=float, default=0.35, help="Silero VAD threshold (default: 0.35)")
    p.add_argument("--min-silence", type=float, default=0.35, help="Min silence to split utterance (default: 0.35s)")
    p.add_argument("--max-speech", type=float, default=6.2, help="Max utterance length before forced split (default: 6.2s)")
    p.add_argument("--llama-port", type=int, default=18080, help="Internal llama-server port (default: 18080)")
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
