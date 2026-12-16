from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    primary_model: str = "gemini-3.5-flash-lite"
    fallback_model: str = "qwen2.5:7b"
    ollama_url: str = "http://localhost:11434"
    llm_timeout_s: float = 30.0
    temperature: float = 0.0

    # agent behaviour
    max_tool_retries: int = 2
    escalate_below_confidence: float = 0.85
    memory_turns: int = 3


settings = Settings()
