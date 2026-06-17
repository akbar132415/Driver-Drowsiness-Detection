from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MonitorConfig:
    model_path: Path = Path("models/face_landmarker.task")
    event_log_path: Path = Path("logs/events.csv")
    alert_log_path: Path = Path("logs/dispatcher_alerts.jsonl")
    snapshot_dir: Path = Path("snapshots")
    camera_index: int = 0
    camera_source: int | str | None = None
    camera_name: str = "Driver Camera"
    camera_location: str = "Cabin"
    target_fps: int = 30
    face_detection_confidence: float = 0.55

    ear_threshold: float = 0.17
    closed_eye_seconds: float = 2.0

    mar_threshold: float = 0.46
    yawn_seconds: float = 1.0
    frequent_yawn_window_seconds: float = 90.0
    frequent_yawn_count: int = 3

    head_drop_threshold: float = 0.66
    head_drop_seconds: float = 1.5

    inattentive_seconds: float = 2.5
    alert_cooldown_seconds: float = 8.0
    recovery_seconds: float = 3.0
    risk_decay_per_second: float = 2.0

    driver_id: str = "DRIVER-001"
    vehicle_id: str = "TRUCK-001"

    @property
    def resolved_camera_source(self) -> int | str:
        return self.camera_source if self.camera_source not in (None, "") else self.camera_index

    @property
    def closed_eye_frames(self) -> int:
        return int(self.closed_eye_seconds * self.target_fps)

    @property
    def yawn_frames(self) -> int:
        return int(self.yawn_seconds * self.target_fps)

    @property
    def head_drop_frames(self) -> int:
        return int(self.head_drop_seconds * self.target_fps)

    @property
    def inattentive_frames(self) -> int:
        return int(self.inattentive_seconds * self.target_fps)

    @property
    def recovery_frames(self) -> int:
        return int(self.recovery_seconds * self.target_fps)
