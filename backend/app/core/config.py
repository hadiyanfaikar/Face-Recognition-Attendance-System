from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    APP_NAME: str = "AI Face Recognition Attendance System"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # GPU & Inference
    USE_GPU: bool = True
    GPU_DEVICE_ID: int = 0
    ONNX_CUDA_MEM_LIMIT_MB: int = 2048

    # Camera
    CAMERA_SOURCE: str = "0"
    CAMERA_WIDTH: int = 1280
    CAMERA_HEIGHT: int = 720
    CAMERA_FPS: int = 30

    # Face Detection (RetinaFace)
    DETECTION_MODEL_NAME: str = "buffalo_l"
    DETECTION_SCORE_THRESHOLD: float = 0.5
    DETECTION_INPUT_SIZE: int = 640
    MODELS_DIR: str = "../models"

    # Recognition (Phase 2+)
    RECOGNITION_SIMILARITY_THRESHOLD: float = 0.45
    DUPLICATE_ATTENDANCE_WINDOW_SECONDS: int = 300

    # Attendance Schedule (Phase 3+)
    WORK_START_TIME: str = "09:00"
    LATE_GRACE_MINUTES: int = 15

    # Database (Phase 3+)
    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/attendance_db"

    @property
    def models_path(self) -> Path:
        path = Path(self.MODELS_DIR)
        if not path.is_absolute():
            path = (BACKEND_DIR / path).resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def parsed_camera_source(self) -> int | str:
        """Return int index for local webcam or str for RTSP/HTTP/file source."""
        return int(self.CAMERA_SOURCE) if self.CAMERA_SOURCE.isdigit() else self.CAMERA_SOURCE


@lru_cache
def get_settings() -> Settings:
    return Settings()
