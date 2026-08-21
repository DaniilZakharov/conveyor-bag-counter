"""Global application configuration via Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for Conveyor Bag Counter application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # General App Config
    APP_NAME: str = "Conveyor Bag Counter"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Device Configuration
    DEVICE: Literal["cuda", "cpu", "auto"] = "cuda"

    # Storage Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    UPLOADS_DIR: Path = DATA_DIR / "uploads"
    OUTPUTS_DIR: Path = DATA_DIR / "outputs"
    MODELS_DIR: Path = DATA_DIR / "models"
    DB_PATH: Path = DATA_DIR / "tasks.db"

    # Upload Constraints
    MAX_UPLOAD_SIZE_MB: int = 500
    ALLOWED_VIDEO_EXTENSIONS: set[str] = {".mp4", ".avi", ".mov", ".mkv"}

    # Detection Parameters (MMDetection RTMDet)
    MODEL_NAME: str = "rtmdet_tiny_bag"
    MODEL_CONFIG_PATH: Path = BASE_DIR / "config" / "rtmdet_tiny_bag_config.py"
    MODEL_WEIGHTS_PATH: Path = MODELS_DIR / "rtmdet_tiny_bag.pth"
    CONFIDENCE_THRESHOLD: float = 0.40
    NMS_IOU_THRESHOLD: float = 0.45

    # Tracking Parameters (ByteTrack)
    TRACK_HIGH_THRESH: float = 0.50
    TRACK_LOW_THRESH: float = 0.20
    TRACK_BUFFER_FRAMES: int = 30
    MATCH_THRESH: float = 0.70

    # Counting Line Geometry (Upper Conveyor Ramp near Truck Entrance)
    # Virtual Counting Line Coordinates: 666, 470 -> 1100, 550 scaled to 640x360
    LINE_START_X: int = 222
    LINE_START_Y: int = 156
    LINE_END_X: int = 366
    LINE_END_Y: int = 183
    MIN_TRACK_AGE: int = 2  # Minimum frames tracked before count is eligible

    # Anomaly Detection Baseline & Thresholds
    WARMUP_BAG_COUNT: int = 10  # Number of verified bags for statistical baseline
    JAM_DURATION_SEC: float = 3.0  # Stationary bag on belt threshold (seconds)
    JAM_SPEED_THRESHOLD_PX: float = 2.0  # Pixel motion per second threshold for stop
    OVERLAP_AREA_RATIO: float = 1.80  # Bbox area vs baseline median ratio
    REVERSE_MOTION_ANGLE_DEG: float = 120.0  # Angle deviation from conveyor flow
    CONFIDENCE_DIP_THRESHOLD: float = 0.25  # Lower bound warning for active learning
    SOURCE_FREEZE_DIFF_THRESHOLD: float = 0.80  # Frame-to-frame pixel change for freeze

    @property
    def resolved_device(self) -> str:
        """Resolve device dynamically if set to auto or fallback if cuda not available."""
        if not TORCH_AVAILABLE:
            return "cpu"
        if self.DEVICE == "cuda":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if self.DEVICE == "cpu":
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def line_coordinates(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return line start and end points as integer tuples."""
        return ((self.LINE_START_X, self.LINE_START_Y), (self.LINE_END_X, self.LINE_END_Y))

    def ensure_directories(self) -> None:
        """Ensure all runtime directories exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        self.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton getter for application settings."""
    settings = Settings()
    settings.ensure_directories()
    return settings
