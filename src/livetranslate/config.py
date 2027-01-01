from dataclasses import dataclass, field
from pathlib import Path


def detect_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent.parent.parent, Path.cwd()):
        if (parent / "models").exists():
            return parent
    return Path.cwd()


@dataclass
class Settings:
    root: Path = field(default_factory=detect_project_root)
    host: str = "0.0.0.0"
    port: int = 8000

    # Threads tuned for i3-8145UE (2 physical cores / 4T): 2t max avoids AVX2 HT contention
    asr_threads: int = 2
    mt_threads: int = 2
    mt_batch_threads: int = 2

    # Audio & VAD tuning (TEN-VAD, tuned for low-latency TV news & movies)
    sample_rate: int = 16000
    vad_window_size: int = 512  # 32ms input chunk @ 16kHz (split to 256 for TEN-VAD)
    vad_threshold: float = 0.35
    vad_min_silence_s: float = 0.40
    vad_min_speech_s: float = 0.20
    vad_soft_max_speech_s: float = 5.2
    vad_max_speech_s: float = 7.2

    # llama-server settings
    llama_host: str = "127.0.0.1"
    llama_port: int = 18080
    llama_ctx_size: int = 512
    mt_temperature: float = 0.2
    mt_max_tokens: int = 220
    mt_model_path: Path | None = None

    # Subtitle buffer & latest-first coalescing queue
    max_history: int = 24
    max_mt_queue: int = 3
    mt_max_age_s: float = 10.0
    mt_coalesce_max_chars: int = 210

    # Initial audio source: "idle", "alsa:<device>", "file:<path>", or "auto"
    initial_source: str = "auto"
    loop_file: bool = False

    @property
    def parakeet_dir(self) -> Path:
        return self.root / "models" / "parakeet-tdt-0.6b-v3-int8"

    @property
    def lid_dir(self) -> Path:
        return self.root / "models" / "whisper-tiny-lid"

    @property
    def sense_voice_dir(self) -> Path:
        return self.root / "models" / "sense-voice-int8"

    @property
    def vad_model(self) -> Path:
        return self.root / "models" / "silero_vad.onnx"

    @property
    def ten_vad_model(self) -> Path:
        return self.root / "models" / "ten-vad.onnx"

    @property
    def mt_gguf(self) -> Path:
        if self.mt_model_path is not None:
            return self.mt_model_path
        return self.root / "models" / "qwen3.5-2b-gguf" / "Qwen3.5-2B-Q4_K_M.gguf"

    @property
    def mt_draft_gguf(self) -> Path:
        return self.root / "models" / "qwen3.5-0.8b-gguf" / "Qwen3.5-0.8B-Q4_K_M.gguf"

    @property
    def llama_server_bin(self) -> Path:
        return self.root / "bin" / "llama-cpp" / "llama-server"
