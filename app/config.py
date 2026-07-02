"""Application configuration loaded from environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Settings loaded from .env file and environment variables."""

    # ComfyUI connection
    comfyui_url: str = "http://localhost:8188"

    # API server
    api_port: int = 8881
    api_key: str = ""

    # Default model (workflow name); empty = first workflow found
    default_model: str = ""

    # Image output
    image_ttl_seconds: int = 3600

    # Workflow directory (relative to project root)
    workflows_dir: str = "workflows"

    # Base URL for image serving (auto-detected if empty)
    base_url: str = ""

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def comfyui_ws_url(self) -> str:
        """WebSocket URL derived from the HTTP URL."""
        return self.comfyui_url.replace("http://", "ws://").replace(
            "https://", "wss://"
        )

    @property
    def workflows_path(self) -> Path:
        """Absolute path to the workflows directory."""
        return Path(self.workflows_dir).resolve()

    @property
    def outputs_path(self) -> Path:
        """Absolute path to the outputs directory."""
        path = Path("outputs").resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
