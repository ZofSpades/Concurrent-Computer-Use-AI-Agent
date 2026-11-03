"""Configuration management."""

from pydantic import field_validator
from pydantic_settings import BaseSettings
from typing import List


class PerceptionConfig(BaseSettings):
    """Perception layer configuration."""
    
    screen_fps: int = 30
    change_threshold: int = 5  # pHash distance
    min_inference_interval: float = 0.2  # seconds
    audio_chunk_size: int = 160  # 10ms at 16kHz
    vad_aggressiveness: int = 2  # 0-3


class InferenceConfig(BaseSettings):
    """Inference layer configuration."""
    
    model_name: str = "claude-3-5-sonnet-20241022"
    max_tokens: int = 1024
    temperature: float = 0.1
    use_prompt_caching: bool = True
    max_inferences_per_second: int = 5
    idle_timeout: float = 2.0  # seconds
    cache_ttl: float = 1.0  # seconds


class ExecutionConfig(BaseSettings):
    """Execution layer configuration."""
    
    max_command_age: float = 2.0  # seconds
    region_size: int = 100  # pixels
    region_change_threshold: int = 8  # pHash distance
    enable_safety_checks: bool = True
    action_queue_size: int = 10


class APIConfig(BaseSettings):
    """API server configuration."""

    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = False
    cors_origins: List[str] = ["http://localhost:3000"]

    @field_validator("port")
    @classmethod
    def _check_port(cls, value: int) -> int:
        # PORT=0 in some shells would bind a random port; use the default.
        return value if 1 <= value <= 65535 else 8000


class Config(BaseSettings):
    """Main configuration."""
    
    # API Keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    deepgram_api_key: str = ""

    # Model provider: auto | anthropic | ollama
    # auto = Claude when ANTHROPIC_API_KEY is set, else the local Ollama model
    model_provider: str = "auto"
    local_model: str = "qwen3-vl:2b-instruct"
    ollama_url: str = "http://127.0.0.1:11434"

    # Speech-to-text provider: auto | deepgram | local | mock
    # auto = Deepgram when DEEPGRAM_API_KEY is set, else the local Whisper model
    stt_provider: str = "auto"
    local_stt_model: str = "base"
    local_stt_device: str = "cpu"
    local_stt_compute_type: str = "int8"
    
    # Component configs
    perception: PerceptionConfig = PerceptionConfig()
    inference: InferenceConfig = InferenceConfig()
    execution: ExecutionConfig = ExecutionConfig()
    api: APIConfig = APIConfig()
    
    # Logging
    log_level: str = "INFO"
    log_format: str = "json"
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Singleton config instance
config = Config()
