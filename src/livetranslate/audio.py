from __future__ import annotations

import asyncio
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

import numpy as np

log = logging.getLogger("livetranslate.audio")

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".mp4", ".mkv", ".webm"}


@dataclass
class AudioDevice:
    id: str  # e.g. "plughw:1,0"
    label: str


def list_alsa_capture_devices() -> list[AudioDevice]:
    """Parse `arecord -l` into selectable ALSA capture devices."""
    try:
        proc = subprocess.run(
            ["arecord", "-l"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except FileNotFoundError:
        return []
    except Exception as exc:
        log.warning("Failed to list ALSA devices: %s", exc)
        return []

    devices: list[AudioDevice] = []
    # Matches: card 1: Device [USB Audio Device], device 0: USB Audio [USB Audio]
    pattern = re.compile(r"^card\s+(\d+):\s+([^\[]+\[[^\]]+\]),\s+device\s+(\d+):\s+(.+)$")
    for line in proc.stdout.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        card_idx, card_name, dev_idx, dev_name = m.groups()
        dev_id = f"plughw:{card_idx},{dev_idx}"
        devices.append(AudioDevice(id=dev_id, label=f"{card_name.strip()} — {dev_name.strip()} ({dev_id})"))
    return devices


def pick_preferred_alsa_device(devices: list[AudioDevice]) -> AudioDevice | None:
    """Prefer external USB audio devices over built-in cards."""
    if not devices:
        return None
    for dev in devices:
        if "usb" in dev.label.lower():
            return dev
    for dev in devices:
        if not dev.id.startswith("plughw:0,"):
            return dev
    return devices[0]


def list_sample_files(root: Path) -> list[dict[str, str]]:
    """Return local sample audio files handy for testing without a mic."""
    results: list[dict[str, str]] = []
    search_dirs = [
        root / "benchmarks" / "samples",
        root / "models" / "parakeet-tdt-0.6b-v3-int8" / "test_wavs",
        root / "models" / "sense-voice-int8" / "test_wavs",
    ]
    for folder in search_dirs:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                rel = str(p.relative_to(root)) if p.is_relative_to(root) else str(p)
                results.append({"path": str(p), "label": rel})
    return results


def build_ffmpeg_cmd(source: str, sample_rate: int = 16000, loop_file: bool = False) -> list[str]:
    """Build an ffmpeg command that outputs mono 16kHz s16le PCM to stdout."""
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if source.startswith("alsa:"):
        dev = source.removeprefix("alsa:").strip() or "default"
        return [
            *base,
            "-f", "alsa",
            "-i", dev,
            "-ac", "1",
            "-ar", str(sample_rate),
            "-f", "s16le",
            "pipe:1",
        ]
    if source.startswith("file:"):
        fpath = source.removeprefix("file:").strip()
        cmd = [*base, "-re"]
        if loop_file:
            cmd.extend(["-stream_loop", "-1"])
        cmd.extend([
            "-i", fpath,
            "-vn",
            "-ac", "1",
            "-ar", str(sample_rate),
            "-f", "s16le",
            "pipe:1",
        ])
        return cmd
    raise ValueError(f"Unsupported audio source: {source!r} (expected 'alsa:<dev>' or 'file:<path>')")


async def stream_audio_chunks(
    source: str,
    sample_rate: int = 16000,
    window_size: int = 512,
    loop_file: bool = False,
) -> AsyncIterator[np.ndarray]:
    """Yield float32 PCM chunks of `window_size` samples from ffmpeg."""
    cmd = build_ffmpeg_cmd(source, sample_rate=sample_rate, loop_file=loop_file)
    log.info("Starting audio capture: %s", " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    bytes_per_chunk = window_size * 2  # int16 = 2 bytes

    try:
        assert proc.stdout is not None
        while True:
            buf = await proc.stdout.readexactly(bytes_per_chunk)
            samples = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
            yield samples
    except asyncio.IncompleteReadError as exc:
        if exc.partial and len(exc.partial) >= 2:
            usable = len(exc.partial) - (len(exc.partial) % 2)
            tail = np.frombuffer(exc.partial[:usable], dtype=np.int16).astype(np.float32) / 32768.0
            if len(tail) < window_size:
                tail = np.pad(tail, (0, window_size - len(tail)))
            yield tail
        rc = await proc.wait()
        if rc != 0:
            err = (await proc.stderr.read()).decode("utf-8", errors="replace").strip() if proc.stderr else ""
            if err:
                raise RuntimeError(f"ffmpeg exited with code {rc}: {err}") from None
    except asyncio.CancelledError:
        raise
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
