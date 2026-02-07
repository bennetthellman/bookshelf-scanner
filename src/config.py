"""Pipeline configuration with environment variable overrides.

All settings can be overridden via environment variables or a ``.env`` file.
"""
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Local LLM via Ollama
    ollama_model: str = "mistral"
    ollama_host: str = "http://localhost:11434"

    # Video frame extraction
    frame_extraction_interval: float = 0.3  # seconds between sampled frames
    frame_quality_threshold: float = 50.0  # 0-100, discard frames below this
    blur_threshold: float = 50.0  # Laplacian variance; lower = blurrier

    # OCR
    ocr_min_confidence: float = 60.0  # discard Tesseract words below this %

    # LLM title resolution
    llm_num_passes: int = 2  # number of LLM passes with varying temperature

    # Paths
    data_dir: Path = Path("data")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "output"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for d in (self.frames_dir, self.output_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)
