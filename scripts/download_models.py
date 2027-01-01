"""Download required local models and llama.cpp Ubuntu x64 binaries."""

from __future__ import annotations

import json
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
LLAMA_DIR = ROOT / "bin" / "llama-cpp"

SILERO_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
TEN_VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/ten-vad.onnx"
LLAMA_RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10"


def download_llama_cpp() -> None:
    if (LLAMA_DIR / "llama-server").exists():
        print("[skip] bin/llama-cpp/llama-server already exists")
        return
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(LLAMA_RELEASE_API, headers={"User-Agent": "livetranslate"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read().decode())

    asset_url = None
    for rel in releases:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            if name.endswith("-bin-ubuntu-x64.tar.gz") and "cuda" not in name and "vulkan" not in name:
                asset_url = asset["browser_download_url"]
                print(f"[download] llama.cpp {rel['tag_name']}: {name}")
                break
        if asset_url:
            break
    if not asset_url:
        raise RuntimeError("Could not find ubuntu-x64 CPU asset in recent llama.cpp releases")

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        urllib.request.urlretrieve(asset_url, tmp_path)
        with tarfile.open(tmp_path, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                parts = Path(m.name).parts
                if len(parts) <= 1:
                    continue
                m.name = str(Path(*parts[1:]))
                tf.extract(m, LLAMA_DIR)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for fn, url in (
        ("silero_vad.onnx", SILERO_VAD_URL),
        ("ten-vad.onnx", TEN_VAD_URL),
    ):
        dest = MODELS_DIR / fn
        if not dest.exists():
            print(f"[download] {fn}")
            urllib.request.urlretrieve(url, dest)
        else:
            print(f"[skip] models/{fn} already exists")

    print("[download] csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8")
    snapshot_download(
        repo_id="csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8",
        local_dir=str(MODELS_DIR / "parakeet-tdt-0.6b-v3-int8"),
    )

    print("[download] csukuangfj/sherpa-onnx-whisper-tiny (INT8 LID)")
    for fn in ("tiny-encoder.int8.onnx", "tiny-decoder.int8.onnx"):
        hf_hub_download(
            repo_id="csukuangfj/sherpa-onnx-whisper-tiny",
            filename=fn,
            local_dir=str(MODELS_DIR / "whisper-tiny-lid"),
        )

    print("[download] csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 (INT8)")
    for fn in ("model.int8.onnx", "tokens.txt", "test_wavs/zh.wav", "test_wavs/ja.wav", "test_wavs/ko.wav", "test_wavs/yue.wav"):
        hf_hub_download(
            repo_id="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
            filename=fn,
            local_dir=str(MODELS_DIR / "sense-voice-int8"),
        )

    print("[download] unsloth/Qwen3.5-2B-GGUF (Qwen3.5-2B-Q4_K_M.gguf, Apache 2.0)")
    hf_hub_download(
        repo_id="unsloth/Qwen3.5-2B-GGUF",
        filename="Qwen3.5-2B-Q4_K_M.gguf",
        local_dir=str(MODELS_DIR / "qwen3.5-2b-gguf"),
    )

    print("[download] unsloth/Qwen3.5-0.8B-GGUF (Qwen3.5-0.8B-Q4_K_M.gguf speculative draft, Apache 2.0)")
    hf_hub_download(
        repo_id="unsloth/Qwen3.5-0.8B-GGUF",
        filename="Qwen3.5-0.8B-Q4_K_M.gguf",
        local_dir=str(MODELS_DIR / "qwen3.5-0.8b-gguf"),
    )

    download_llama_cpp()
    print("All models and binaries are ready.")


if __name__ == "__main__":
    main()
