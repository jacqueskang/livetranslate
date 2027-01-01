from __future__ import annotations

import asyncio
import atexit
import json
import logging
import subprocess
import time
from typing import AsyncIterator

import httpx

from .config import Settings

log = logging.getLogger("livetranslate.mt")


SYSTEM_PROMPT = (
    "你是影视中文字幕翻译。将用户发的每句外语口语（可能含少量语音识别谐音错词）"
    "结合上文自然意译为简体中文字幕。只输出当前这句的中文译文，不要解释。"
    "如果同一段明显包含一问一答或两人交替对话，请换行并在每句前加「— 」；普通单人话语不要换行。"
)


class HyMtTranslator:
    """Managed llama-server wrapper for local GGUF streaming translation (default: Qwen3.5-2B Q4_K_M, Apache 2.0)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._proc: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._base_url = f"http://{settings.llama_host}:{settings.llama_port}"
        self._start_lock = asyncio.Lock()
        self._atexit_registered = False

    async def start(self) -> None:
        async with self._start_lock:
            if self._proc is not None and self._proc.poll() is None:
                return

            if not self.settings.llama_server_bin.exists():
                raise FileNotFoundError(f"llama-server binary not found: {self.settings.llama_server_bin}")
            if not self.settings.mt_gguf.exists():
                raise FileNotFoundError(f"MT GGUF model not found: {self.settings.mt_gguf}")

            if self._client is not None:
                await self._client.aclose()
                self._client = None

            cmd = [
                str(self.settings.llama_server_bin),
                "-m", str(self.settings.mt_gguf),
                "--host", self.settings.llama_host,
                "--port", str(self.settings.llama_port),
                "-t", str(self.settings.mt_threads),
                "-tb", str(self.settings.mt_batch_threads),
                "-c", str(self.settings.llama_ctx_size),
                "-np", "1",
                "--cache-ram", "0",
                "-fa", "on",
                "--reasoning-budget", "0",
                "--no-warmup",
                "--log-disable",
            ]
            log.info("Starting llama-server: %s", " ".join(cmd))
            t0 = time.perf_counter()
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if not self._atexit_registered:
                atexit.register(self._terminate_sync)
                self._atexit_registered = True

            self._client = httpx.AsyncClient(base_url=self._base_url, timeout=httpx.Timeout(60.0, connect=5.0))

            deadline = t0 + 60.0
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
                try:
                    resp = await self._client.get("/health", timeout=1.0)
                    if resp.status_code == 200:
                        log.info("llama-server ready in %.2fs", time.perf_counter() - t0)
                        # Warm up KV prefix cache once
                        async for _ in self._stream_once("Bonjour."):
                            pass
                        return
                except Exception:
                    pass
                await asyncio.sleep(0.2)
            await self.stop()
            raise TimeoutError("Timed out waiting for llama-server /health")

    def _terminate_sync(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    async def stop(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._proc is not None and self._proc.poll() is None:
            log.info("Stopping llama-server (pid=%s)", self._proc.pid)
            self._proc.terminate()
            try:
                await asyncio.to_thread(self._proc.wait, 5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                await asyncio.to_thread(self._proc.wait, 2.0)
        self._proc = None

    async def translate_stream(
        self, text: str, context: tuple[str, str] | None = None
    ) -> AsyncIterator[str]:
        """Yield incremental Simplified Chinese chunks from Qwen3.5-2B (auto-restarts if crashed)."""
        if self._proc is None or self._proc.poll() is not None or self._client is None:
            log.warning("llama-server not running; restarting automatically...")
            await self.start()
        async for chunk in self._stream_once(text, context=context):
            yield chunk

    async def _stream_once(
        self, text: str, context: tuple[str, str] | None = None
    ) -> AsyncIterator[str]:
        if self._client is None:
            raise RuntimeError("HyMtTranslator is not started")

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if context is not None:
            prev_src, prev_zh = context
            prev_src = prev_src[-110:].lstrip()
            prev_zh = prev_zh[-70:].lstrip()
            if prev_src and prev_zh:
                messages.append({"role": "user", "content": prev_src})
                messages.append({"role": "assistant", "content": prev_zh})
        messages.append({"role": "user", "content": text})

        payload = {
            "messages": messages,
            "temperature": self.settings.mt_temperature,
            "top_k": 20,
            "top_p": 0.6,
            "repeat_penalty": 1.05,
            "max_tokens": self.settings.mt_max_tokens,
            "stream": True,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }

        async with self._client.stream("POST", "/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data: "):
                    continue
                body = line[6:]
                if body == "[DONE]":
                    break
                try:
                    data = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = data.get("choices")
                if not choices:
                    continue
                delta = choices[0].get("delta", {}).get("content")
                if delta:
                    yield delta
