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
    "你是实时中文字幕翻译机。结合上文意译当前句（遇听写小错按语境顺译），"
    "只输出一行纯中文译文，严禁分析、解释或使用星号和换行。"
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
                "--cache-ram", "64",
                "--no-cache-idle-slots",
                "-fa", "on",
                "--reasoning-budget", "0",
                "--no-warmup",
                "--log-disable",
            ]
            # Enable speculative decoding with Qwen3.5-0.8B draft model when using default 2B model
            if self.settings.mt_model_path is None and self.settings.mt_draft_gguf.exists():
                cmd.extend(["-md", str(self.settings.mt_draft_gguf), "--spec-draft-n-max", "6"])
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

        # Keep system message identical across all calls so --cache-ram 64 hits prefix cache 100%.
        # When queue is idle, include a compact 1-turn (prev_src, prev_zh) for context & ASR typo correction.
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if context is not None:
            prev_src, prev_zh = context
            prev_src = prev_src[-75:].lstrip()
            prev_zh = prev_zh[-38:].lstrip()
            if prev_src and prev_zh:
                messages.append({"role": "user", "content": f"原文：{prev_src}"})
                messages.append({"role": "assistant", "content": prev_zh})
        messages.append({"role": "user", "content": f"原文：{text}"})

        # Dynamic token budget + hard stop sequences prevent the 2B model from ever
        # slipping into multi-line chatbot/teacher explanations on short questions like 'Comment?'.
        max_tok = min(self.settings.mt_max_tokens, max(32, int(len(text) * 1.15) + 12))
        payload = {
            "messages": messages,
            "temperature": self.settings.mt_temperature,
            "top_k": 20,
            "top_p": 0.6,
            "repeat_penalty": 1.05,
            "max_tokens": max_tok,
            "stop": ["\n", "**", "原句分析"],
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
