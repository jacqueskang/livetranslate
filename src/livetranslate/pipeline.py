from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .asr import AsrSegment, VadAsrEngine
from .audio import list_alsa_capture_devices, pick_preferred_alsa_device, stream_audio_chunks
from .config import Settings
from .mt import HyMtTranslator

log = logging.getLogger("livetranslate.pipeline")

# Short standalone utterances that are already complete and should never wait in the fragment buffer
_COMPLETE_SHORT_REPLIES = {
    "yes", "no", "yeah", "yep", "nope", "okay", "ok", "sure", "right", "wait",
    "stop", "sorry", "thanks", "thank you", "please", "hello", "hi", "hey", "bye",
    "peace", "fine", "good", "great", "what", "why", "who", "where", "really", "wow",
    "oui", "non", "ouais", "merci", "pardon", "salut", "bonjour", "bonsoir",
    "attends", "d'accord", "voilà", "voila", "exact", "hein", "quoi", "super", "bien",
}


def _is_incomplete_fragment(seg: AsrSegment) -> bool:
    """Detect clipped 1-4 word fragments without terminal punctuation (e.g. 'Whether it')."""
    if not seg.needs_translation or seg.audio_duration_s >= 2.2:
        return False
    text = seg.text.strip()
    if not text or text[-1] in ".?!…:;":
        return False
    words = text.split()
    if not (1 <= len(words) <= 4):
        return False
    norm = " ".join(w.strip(".,?!…:;\"'()").lower() for w in words)
    return norm not in _COMPLETE_SHORT_REPLIES


@dataclass
class SubtitleItem:
    id: int
    ts: str
    lang: str = ""
    lang_label: str = ""
    src: str = ""
    zh: str = ""
    audio_s: float = 0.0
    lid_ms: float = 0.0
    asr_ms: float = 0.0
    ttft_ms: float = 0.0
    mt_ms: float = 0.0
    done: bool = False
    skipped: bool = False


class LiveTranslatePipeline:
    """Orchestrates Audio -> VAD+ASR -> Streaming HY-MT -> WebSocket subscribers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.asr: VadAsrEngine | None = None
        self.mt = HyMtTranslator(settings)
        self._asr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")

        self._history: deque[SubtitleItem] = deque(maxlen=settings.max_history)
        self._next_id = 1

        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._mt_queue: asyncio.Queue[tuple[SubtitleItem, float]] = asyncio.Queue(maxsize=settings.max_mt_queue)

        self._audio_task: asyncio.Task[None] | None = None
        self._mt_task: asyncio.Task[None] | None = None
        self._watch_task: asyncio.Task[None] | None = None
        self._live_preview: dict[str, Any] | None = None

        self.source: str = "idle"
        self.auto_mode: bool = False
        self.state: str = "starting"  # starting | idle | waiting_device | listening | paused | error
        self.error: str | None = None
        self.paused: bool = False
        self.audio_level: float = 0.0
        self.current_lang: str = ""
        self.current_lang_label: str = ""
        self.loop_file: bool = settings.loop_file
        self._last_activity_mono: float = time.monotonic()
        self._last_mt_ctx: tuple[str, str, str, float] | None = None
        self._pending_frag: AsrSegment | None = None
        self._frag_flush_task: asyncio.Task[None] | None = None
        self._prefs_path: Path = settings.root / "data" / "ui_prefs.json"
        self.prefs: dict[str, Any] = self._load_prefs()

    def _load_prefs(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {"zh_size": 120, "show_src": True, "show_meta": False, "auto_scroll": True}
        try:
            if self._prefs_path.exists():
                saved = json.loads(self._prefs_path.read_text(encoding="utf-8"))
                if isinstance(saved, dict):
                    if isinstance(saved.get("zh_size"), (int, float)):
                        defaults["zh_size"] = max(48, min(240, int(saved["zh_size"])))
                    if isinstance(saved.get("show_src"), bool):
                        defaults["show_src"] = saved["show_src"]
                    if isinstance(saved.get("show_meta"), bool):
                        defaults["show_meta"] = saved["show_meta"]
                    if isinstance(saved.get("auto_scroll"), bool):
                        defaults["auto_scroll"] = saved["auto_scroll"]
        except Exception as exc:
            log.warning("Failed to load UI prefs from %s: %s", self._prefs_path, exc)
        return defaults

    def _save_prefs(self) -> None:
        try:
            self._prefs_path.parent.mkdir(parents=True, exist_ok=True)
            self._prefs_path.write_text(json.dumps(self.prefs, indent=2), encoding="utf-8")
        except Exception as exc:
            log.warning("Failed to save UI prefs to %s: %s", self._prefs_path, exc)

    async def update_prefs(
        self,
        zh_size: int | None = None,
        show_src: bool | None = None,
        show_meta: bool | None = None,
        auto_scroll: bool | None = None,
    ) -> dict[str, Any]:
        self._last_activity_mono = time.monotonic()
        if zh_size is not None:
            self.prefs["zh_size"] = max(48, min(240, int(zh_size)))
        if show_src is not None:
            self.prefs["show_src"] = bool(show_src)
        if show_meta is not None:
            self.prefs["show_meta"] = bool(show_meta)
        if auto_scroll is not None:
            self.prefs["auto_scroll"] = bool(auto_scroll)
        self._save_prefs()
        await self._broadcast({"type": "prefs", "prefs": dict(self.prefs)})
        return dict(self.prefs)

    async def start(self) -> None:
        log.info("Initializing ASR and MT engines...")
        self.state = "starting"
        # Load Parakeet + Silero VAD in dedicated ASR thread while starting llama-server in parallel
        loop = asyncio.get_running_loop()
        asr_future = loop.run_in_executor(self._asr_executor, VadAsrEngine, self.settings)
        mt_future = self.mt.start()
        self.asr, _ = await asyncio.gather(asr_future, mt_future)

        self._mt_task = asyncio.create_task(self._mt_worker(), name="mt-worker")
        self.state = "idle"

        initial = self.settings.initial_source
        if initial == "auto":
            await self.set_source("auto")
        elif initial and initial != "idle":
            await self.set_source(initial, loop_file=self.settings.loop_file)
        else:
            await self._broadcast_status()

    async def stop(self) -> None:
        await self._stop_watch_task()
        await self._stop_audio_task()
        if self._mt_task is not None:
            self._mt_task.cancel()
            try:
                await self._mt_task
            except asyncio.CancelledError:
                pass
            self._mt_task = None
        await self.mt.stop()
        self._asr_executor.shutdown(wait=False)

    def status_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "source": self.source,
            "auto_mode": self.auto_mode,
            "paused": self.paused,
            "error": self.error,
            "audio_level": round(self.audio_level, 3),
            "mt_queue": self._mt_queue.qsize(),
            "current_lang": self.current_lang,
            "current_lang_label": self.current_lang_label,
            "idle_seconds": round(max(0.0, time.monotonic() - self._last_activity_mono), 1),
        }

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=200)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def get_history(self) -> list[dict[str, Any]]:
        return [asdict(item) for item in self._history]

    async def _broadcast(self, event: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for q in list(self._subscribers):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    async def _broadcast_status(self) -> None:
        await self._broadcast({"type": "status", "status": self.status_dict()})

    async def clear_history(self) -> None:
        self._last_activity_mono = time.monotonic()
        self._cancel_pending_frag()
        self._history.clear()
        self._live_preview = None
        self._last_mt_ctx = None
        await self._broadcast({"type": "clear"})

    async def wake(self) -> None:
        """Reset idle timer and re-open ALSA capture cleanly after system resume from S3 suspend."""
        self._last_activity_mono = time.monotonic()
        self._cancel_pending_frag()
        self._last_mt_ctx = None
        log.info("System resume wake received -> resetting idle timer and refreshing audio stream")
        if self.auto_mode:
            await self.set_source("auto")
        elif self.source.startswith("alsa:"):
            await self._start_audio_stream(self.source, loop_file=False)
        else:
            await self._broadcast_status()

    async def set_paused(self, paused: bool) -> None:
        self._last_activity_mono = time.monotonic()
        self.paused = paused
        if paused:
            await self._flush_pending_frag()
        self._live_preview = None
        await self._broadcast({"type": "preview", "preview": None})
        if self.asr is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._asr_executor, self.asr.reset)
        if self.source != "idle" and self.state in ("listening", "paused"):
            self.state = "paused" if paused else "listening"
        await self._broadcast_status()

    async def _stop_audio_task(self) -> None:
        if self._audio_task is not None:
            self._audio_task.cancel()
            try:
                await self._audio_task
            except asyncio.CancelledError:
                pass
            self._audio_task = None

    async def _stop_watch_task(self) -> None:
        if self._watch_task is not None:
            self._watch_task.cancel()
            try:
                await self._watch_task
            except asyncio.CancelledError:
                pass
            self._watch_task = None

    async def _start_audio_stream(self, source: str, loop_file: bool = False) -> None:
        await self._stop_audio_task()
        self.error = None
        self.audio_level = 0.0
        self.loop_file = loop_file
        self._last_mt_ctx = None
        self._cancel_pending_frag()

        if self.asr is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._asr_executor, self.asr.reset)

        self.source = source
        self.state = "paused" if self.paused else "listening"
        await self._broadcast_status()
        self._audio_task = asyncio.create_task(
            self._audio_worker(source, loop_file),
            name=f"audio-worker:{source}",
        )

    async def set_source(self, source: str, loop_file: bool = False) -> None:
        self._last_activity_mono = time.monotonic()
        await self._stop_watch_task()
        await self._stop_audio_task()
        self.error = None
        self.audio_level = 0.0
        self.loop_file = loop_file
        self._last_mt_ctx = None
        self._cancel_pending_frag()

        if source == "auto":
            self.auto_mode = True
            devices = await asyncio.to_thread(list_alsa_capture_devices)
            picked = pick_preferred_alsa_device(devices)
            if picked is not None:
                log.info("Auto mode selected ALSA device: %s (%s)", picked.id, picked.label)
                await self._start_audio_stream(f"alsa:{picked.id}", loop_file=False)
            else:
                self.source = "auto"
                self.state = "waiting_device"
                log.info("Auto mode waiting for USB/ALSA capture device...")
                await self._broadcast_status()
            self._watch_task = asyncio.create_task(self._auto_watch_worker(), name="alsa-auto-watch")
            return

        self.auto_mode = False
        if not source or source == "idle":
            self.source = "idle"
            self.state = "idle"
            await self._broadcast_status()
            return

        await self._start_audio_stream(source, loop_file=loop_file)

    async def _auto_watch_worker(self) -> None:
        """Poll for USB/ALSA capture devices and auto-attach / upgrade / recover in plug-and-play mode."""
        while self.auto_mode:
            await asyncio.sleep(3.0)
            if not self.auto_mode:
                break
            devices = await asyncio.to_thread(list_alsa_capture_devices)
            picked = pick_preferred_alsa_device(devices)
            running = self._audio_task is not None and not self._audio_task.done()

            if running:
                # If currently on built-in card 0 and an external USB audio device is plugged in, auto-upgrade!
                if (
                    picked is not None
                    and self.source.startswith("alsa:plughw:0,")
                    and f"alsa:{picked.id}" != self.source
                ):
                    log.info("Hot-plug detected preferred external device %s (%s); switching from %s", picked.id, picked.label, self.source)
                    await self._start_audio_stream(f"alsa:{picked.id}", loop_file=False)
                continue

            if picked is not None:
                log.info("Hot-plug detected ALSA device: %s (%s)", picked.id, picked.label)
                await self._start_audio_stream(f"alsa:{picked.id}", loop_file=False)
            elif self.state != "waiting_device":
                self.source = "auto"
                self.state = "waiting_device"
                self.error = None
                await self._broadcast_status()

    def _cancel_pending_frag(self) -> None:
        self._pending_frag = None
        if self._frag_flush_task is not None and not self._frag_flush_task.done():
            self._frag_flush_task.cancel()
        self._frag_flush_task = None

    async def _flush_pending_frag(self) -> None:
        frag = self._pending_frag
        self._pending_frag = None
        if self._frag_flush_task is not None and not self._frag_flush_task.done():
            if self._frag_flush_task is not asyncio.current_task():
                self._frag_flush_task.cancel()
        self._frag_flush_task = None
        if frag is not None:
            await self._emit_single_segment(frag)

    async def _delayed_frag_flush(self) -> None:
        try:
            await asyncio.sleep(0.55)
            await self._flush_pending_frag()
        except asyncio.CancelledError:
            pass

    async def _emit_asr_segments(self, segments: list[AsrSegment]) -> None:
        if segments:
            self._last_activity_mono = time.monotonic()
        for seg in segments:
            if self._pending_frag is not None:
                frag = self._pending_frag
                self._cancel_pending_frag()
                if seg.needs_translation and seg.lang == frag.lang:
                    seg = AsrSegment(
                        text=f"{frag.text} {seg.text}",
                        lang=seg.lang,
                        lang_label=seg.lang_label,
                        audio_duration_s=frag.audio_duration_s + seg.audio_duration_s,
                        lid_ms=frag.lid_ms + seg.lid_ms,
                        infer_ms=frag.infer_ms + seg.infer_ms,
                        needs_translation=True,
                    )
                    log.info("[ASR merge] Merged clipped fragment -> %s", seg.text)
                else:
                    await self._emit_single_segment(frag)

            if _is_incomplete_fragment(seg):
                self._pending_frag = seg
                self._frag_flush_task = asyncio.create_task(self._delayed_frag_flush())
                continue

            await self._emit_single_segment(seg)

    async def _emit_single_segment(self, seg: AsrSegment) -> None:
        lang_changed = seg.lang != self.current_lang
        self.current_lang = seg.lang
        self.current_lang_label = seg.lang_label

        if seg.needs_translation:
            item = SubtitleItem(
                id=self._next_id,
                ts=datetime.now().strftime("%H:%M:%S"),
                lang=seg.lang,
                lang_label=seg.lang_label,
                src=seg.text,
                audio_s=round(seg.audio_duration_s, 2),
                lid_ms=round(seg.lid_ms, 0),
                asr_ms=round(seg.infer_ms, 0),
                done=False,
            )
        else:
            # Chinese detected -> display directly without translation!
            item = SubtitleItem(
                id=self._next_id,
                ts=datetime.now().strftime("%H:%M:%S"),
                lang=seg.lang,
                lang_label=seg.lang_label,
                src="",
                zh=seg.text,
                audio_s=round(seg.audio_duration_s, 2),
                lid_ms=round(seg.lid_ms, 0),
                asr_ms=round(seg.infer_ms, 0),
                done=True,
            )

        self._next_id += 1
        self._history.append(item)

        log.info(
            "[ASR #%d | %s | %.2fs -> LID %.0fms + ASR %.0fms%s] %s",
            item.id,
            item.lang,
            item.audio_s,
            item.lid_ms,
            item.asr_ms,
            " | direct-ZH" if not seg.needs_translation else "",
            seg.text,
        )
        await self._broadcast({"type": "asr", "item": asdict(item)})
        if lang_changed:
            await self._broadcast_status()

        if not seg.needs_translation:
            return

        # Latest-first queue: if full, drop the oldest pending item so newest speech is prioritized
        if self._mt_queue.full():
            try:
                dropped, _ = self._mt_queue.get_nowait()
                dropped.zh = "（已略过）"
                dropped.skipped = True
                dropped.done = True
                log.info("[MT  #%d] Skipped (queue full, prioritizing latest)", dropped.id)
                await self._broadcast({"type": "mt_done", "item": asdict(dropped)})
                self._mt_queue.task_done()
            except asyncio.QueueEmpty:
                pass
        await self._mt_queue.put((item, time.monotonic()))

    async def _audio_worker(self, source: str, loop_file: bool) -> None:
        assert self.asr is not None
        last_level_push = 0.0
        try:
            async for chunk in stream_audio_chunks(
                source,
                sample_rate=self.settings.sample_rate,
                window_size=self.settings.vad_window_size,
                loop_file=loop_file,
            ):
                if self.paused:
                    continue
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                self.audio_level = min(1.0, rms * 6.0)
                now = time.monotonic()
                if now - last_level_push >= 0.25:
                    last_level_push = now
                    await self._broadcast({"type": "level", "audio_level": round(self.audio_level, 3)})

                loop = asyncio.get_running_loop()
                allow_preview = self._mt_queue.qsize() <= 1
                segments, preview = await loop.run_in_executor(
                    self._asr_executor, self.asr.accept_chunk, chunk, allow_preview
                )
                if self.asr.speech_duration_s >= 0.3:
                    self._last_activity_mono = time.monotonic()
                if segments:
                    if self._live_preview is not None:
                        self._live_preview = None
                        await self._broadcast({"type": "preview", "preview": None})
                    await self._emit_asr_segments(segments)
                elif preview is not None:
                    self._live_preview = asdict(preview)
                    await self._broadcast({"type": "preview", "preview": self._live_preview})
                elif self._live_preview is not None and not self.asr.is_speech_active:
                    self._live_preview = None
                    await self._broadcast({"type": "preview", "preview": None})

            # Stream finished naturally (e.g. non-looping test file) -> flush tail
            if self._live_preview is not None:
                self._live_preview = None
                await self._broadcast({"type": "preview", "preview": None})
            loop = asyncio.get_running_loop()
            tail_segments = await loop.run_in_executor(self._asr_executor, self.asr.flush)
            if tail_segments:
                await self._emit_asr_segments(tail_segments)
            await self._flush_pending_frag()

            self.audio_level = 0.0
            if self.auto_mode:
                self.state = "waiting_device"
                self.source = "auto"
            else:
                self.state = "idle"
                self.source = "idle"
            await self._broadcast_status()
            log.info("Audio stream ended cleanly.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Audio worker stopped for %s: %s", source, exc)
            self.audio_level = 0.0
            if self.auto_mode:
                self.state = "waiting_device"
                self.source = "auto"
                self.error = f"音频设备已断开，等待重新接入... ({exc})"
            else:
                self.state = "error"
                self.error = str(exc)
            await self._broadcast_status()

    async def _mt_worker(self) -> None:
        while True:
            item, enqueued_mono = await self._mt_queue.get()
            age_s = time.monotonic() - enqueued_mono
            if age_s > self.settings.mt_max_age_s:
                item.zh = "（已略过）"
                item.skipped = True
                item.done = True
                log.info("[MT  #%d] Skipped stale utterance (age=%.1fs > %.1fs)", item.id, age_s, self.settings.mt_max_age_s)
                await self._broadcast({"type": "mt_done", "item": asdict(item)})
                self._mt_queue.task_done()
                continue

            t0 = time.perf_counter()
            ttft_ms = 0.0
            parts: list[str] = []
            ctx: tuple[str, str] | None = None
            if self._last_mt_ctx is not None:
                ctx_lang, ctx_src, ctx_zh, ctx_ts = self._last_mt_ctx
                if ctx_lang == item.lang and (time.monotonic() - ctx_ts) <= 18.0:
                    ctx = (ctx_src, ctx_zh)
            try:
                async for delta in self.mt.translate_stream(item.src, context=ctx):
                    if not parts:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    parts.append(delta)
                    item.zh = "".join(parts)
                    await self._broadcast({"type": "mt_delta", "id": item.id, "delta": delta})
                item.zh = "".join(parts).strip()
                item.ttft_ms = round(ttft_ms, 0)
                item.mt_ms = round((time.perf_counter() - t0) * 1000.0, 0)
                item.done = True
                if item.zh:
                    self._last_mt_ctx = (item.lang, item.src, item.zh, time.monotonic())
                log.info(
                    "[MT  #%d | TTFT=%.0fms, total=%.0fms] %s",
                    item.id, item.ttft_ms, item.mt_ms, item.zh,
                )
                await self._broadcast({"type": "mt_done", "item": asdict(item)})
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("MT failed for #%d", item.id)
                item.zh = f"（翻译失败：{exc}）"
                item.done = True
                await self._broadcast({"type": "mt_done", "item": asdict(item)})
            finally:
                self._mt_queue.task_done()
