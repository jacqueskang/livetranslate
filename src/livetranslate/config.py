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

    # Audio & VAD tuning (TEN-VAD + GTCRN denoiser)
    sample_rate: int = 16000
    vad_window_size: int = 512  # 32ms input chunk @ 16kHz (split to 256 for TEN-VAD)
    vad_threshold: float = 0.35
    vad_min_silence_s: float = 0.28
    vad_min_speech_s: float = 0.20
    vad_soft_max_speech_s: float = 3.8
    vad_max_speech_s: float = 6.2

    # llama-server settings
    llama_host: str = "127.0.0.1"
    llama_port: int = 18080
    llama_ctx_size: int = 512
    mt_temperature: float = 0.2
    mt_max_tokens: int = 180
    mt_model_path: Path | None = None

    # Subtitle buffer & latest-first queue
    max_history: int = 24
    max_mt_queue: int = 2
    mt_max_age_s: float = 10.0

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
    def denoiser_model(self) -> Path:
        return self.root / "models" / "gtcrn_simple.onnx"

    @property
    def mt_gguf(self) -> Path:
        if self.mt_model_path is not None:
            return self.mt_model_path
        return self.root / "models" / "qwen3.5-2b-gguf" / "Qwen3.5-2B-Q4_K_M.gguf"

    @property
    def llama_server_bin(self) -> Path:
        return self.root / "bin" / "llama-cpp" / "llama-server"
