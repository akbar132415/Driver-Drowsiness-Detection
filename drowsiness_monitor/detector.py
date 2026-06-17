from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .config import MonitorConfig
from .event_log import EventLogger
from .geometry import average_eye_aspect_ratio, head_drop_ratio, mouth_aspect_ratio
from .notifications import DispatcherNotifier


@dataclass
class FrameAnalysis:
    status: str = "NO FACE"
    severity: str = "UNKNOWN"
    risk_score: float = 0.0
    ear: float = 0.0
    mar: float = 0.0
    head_drop: float = 0.0
    face_detected: bool = False
    closed_eye_seconds: float = 0.0
    yawn_count: int = 0
    alert_count: int = 0
    active_signals: list[str] = field(default_factory=list)
    recommendation: str = "Verify camera position."


class DriverMonitor:
    def __init__(self, config: MonitorConfig | None = None):
        self.config = config or MonitorConfig()
        self.event_logger = EventLogger(Path(self.config.event_log_path))
        self.notifier = DispatcherNotifier(Path(self.config.alert_log_path))
        self.landmarker = self._create_landmarker()
        self.timestamp_ms = 0
        self.closed_eye_frames = 0
        self.yawn_frames = 0
        self.head_drop_frames = 0
        self.no_face_frames = 0
        self.recovery_frames = 0
        self.yawn_count = 0
        self.alert_count = 0
        self.risk_score = 0.0
        self.alert_active = False
        self.last_alert_timestamp_ms = -10_000_000
        self.yawn_timestamps: list[int] = []

    def _create_landmarker(self):
        model_path = Path(self.config.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe model: {model_path}")

        base_options = python.BaseOptions(model_asset_path=str(model_path))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=self.config.face_detection_confidence,
            running_mode=vision.RunningMode.VIDEO,
        )
        return vision.FaceLandmarker.create_from_options(options)

    def analyze(self, frame) -> FrameAnalysis:
        height, width, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
        self.timestamp_ms += int(1000 / self.config.target_fps)

        if not result.face_landmarks:
            return self._handle_no_face()

        landmarks = result.face_landmarks[0]
        ear = average_eye_aspect_ratio(landmarks, width, height)
        mar = mouth_aspect_ratio(landmarks, width, height)
        head_drop = head_drop_ratio(landmarks)
        return self._update_state(ear, mar, head_drop)

    def _handle_no_face(self) -> FrameAnalysis:
        self.no_face_frames += 1
        self.closed_eye_frames = 0
        self.yawn_frames = 0
        self.head_drop_frames = 0

        signals: list[str] = []
        if self.no_face_frames >= self.config.inattentive_frames:
            signals.append("Driver inattentive or camera obstructed")
            self.risk_score = min(100.0, self.risk_score + 0.8)
            if not self.alert_active:
                self._maybe_alert("INATTENTIVE", "HIGH", signals, 0.0, 0.0, 0.0)
                self.alert_active = True

        return self._analysis("NO FACE", "HIGH" if signals else "UNKNOWN", 0.0, 0.0, 0.0, signals)

    def _update_state(self, ear: float, mar: float, head_drop: float) -> FrameAnalysis:
        self.no_face_frames = 0
        signals: list[str] = []

        if ear < self.config.ear_threshold:
            self.closed_eye_frames += 1
        else:
            self.closed_eye_frames = 0

        if mar > self.config.mar_threshold:
            self.yawn_frames += 1
        else:
            self.yawn_frames = 0

        if head_drop > self.config.head_drop_threshold:
            self.head_drop_frames += 1
        else:
            self.head_drop_frames = 0

        if self.closed_eye_frames >= self.config.closed_eye_frames:
            signals.append("Prolonged eye closure")
            self.risk_score = min(100.0, self.risk_score + 1.5)

        if self.yawn_frames == self.config.yawn_frames:
            self.yawn_count += 1
            self.yawn_timestamps.append(self.timestamp_ms)
            self.event_logger.append(
                self.config.driver_id,
                self.config.vehicle_id,
                "YAWN_DETECTED",
                "MEDIUM",
                self.risk_score,
                ear,
                mar,
                head_drop,
                ["Mouth aspect ratio exceeded threshold"],
            )

        self._trim_yawn_window()
        if len(self.yawn_timestamps) >= self.config.frequent_yawn_count:
            signals.append("Frequent yawning")
            self.risk_score = min(100.0, self.risk_score + 0.6)

        if self.head_drop_frames >= self.config.head_drop_frames:
            signals.append("Head nodding")
            self.risk_score = min(100.0, self.risk_score + 1.0)

        if not signals:
            self.risk_score = max(0.0, self.risk_score - self.config.risk_decay_per_second / self.config.target_fps)

        severity = self._severity()
        status = "DROWSINESS ALERT" if signals and severity in {"HIGH", "CRITICAL"} else self._normal_status(ear, mar, head_drop)

        if signals and severity in {"HIGH", "CRITICAL"}:
            if not self.alert_active:
                self._maybe_alert("DROWSINESS_ALERT", severity, signals, ear, mar, head_drop)
            self.alert_active = True
            self.recovery_frames = 0
        elif self.alert_active:
            self.recovery_frames += 1
            status = "RECOVERING"
            if self.recovery_frames >= self.config.recovery_frames:
                self.alert_active = False

        return self._analysis(status, severity, ear, mar, head_drop, signals)

    def _maybe_alert(
        self,
        event_type: str,
        severity: str,
        signals: list[str],
        ear: float,
        mar: float,
        head_drop: float,
    ) -> None:
        cooldown_ms = int(self.config.alert_cooldown_seconds * 1000)
        if self.timestamp_ms - self.last_alert_timestamp_ms < cooldown_ms:
            return

        self.alert_count += 1
        self.last_alert_timestamp_ms = self.timestamp_ms
        self.event_logger.append(
            self.config.driver_id,
            self.config.vehicle_id,
            event_type,
            severity,
            self.risk_score,
            ear,
            mar,
            head_drop,
            signals,
        )
        self.notifier.send(
            {
                "driver_id": self.config.driver_id,
                "vehicle_id": self.config.vehicle_id,
                "camera_name": self.config.camera_name,
                "camera_location": self.config.camera_location,
                "event_type": event_type,
                "severity": severity,
                "risk_score": round(self.risk_score, 1),
                "signals": signals,
                "recommendation": self._recommendation(severity, signals),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            }
        )

    def _trim_yawn_window(self) -> None:
        window_ms = int(self.config.frequent_yawn_window_seconds * 1000)
        self.yawn_timestamps = [ts for ts in self.yawn_timestamps if self.timestamp_ms - ts <= window_ms]

    def _severity(self) -> str:
        if self.risk_score >= 80:
            return "CRITICAL"
        if self.risk_score >= 55:
            return "HIGH"
        if self.risk_score >= 25:
            return "MEDIUM"
        return "LOW"

    def _normal_status(self, ear: float, mar: float, head_drop: float) -> str:
        if ear < self.config.ear_threshold:
            return "EYES CLOSED"
        if mar > self.config.mar_threshold:
            return "YAWNING"
        if head_drop > self.config.head_drop_threshold:
            return "HEAD DOWN"
        return "AWAKE"

    def _analysis(
        self,
        status: str,
        severity: str,
        ear: float,
        mar: float,
        head_drop: float,
        signals: list[str],
    ) -> FrameAnalysis:
        return FrameAnalysis(
            status=status,
            severity=severity,
            risk_score=round(self.risk_score, 1),
            ear=ear,
            mar=mar,
            head_drop=head_drop,
            face_detected=status != "NO FACE",
            closed_eye_seconds=self.closed_eye_frames / self.config.target_fps,
            yawn_count=self.yawn_count,
            alert_count=self.alert_count,
            active_signals=signals,
            recommendation=self._recommendation(severity, signals),
        )

    def _recommendation(self, severity: str, signals: list[str]) -> str:
        if severity == "CRITICAL":
            return "Notify dispatcher immediately and instruct driver to pull over safely."
        if severity == "HIGH":
            return "Contact driver and recommend a safety break."
        if signals:
            return "Monitor closely for escalation."
        return "Continue monitoring."

    def draw_overlay(self, frame, analysis: FrameAnalysis):
        color = (0, 180, 0)
        if analysis.severity == "MEDIUM":
            color = (0, 190, 255)
        elif analysis.severity in {"HIGH", "CRITICAL"}:
            color = (0, 0, 255)

        cv2.rectangle(frame, (14, 14), (440, 158), (18, 24, 32), -1)
        cv2.putText(frame, f"Status: {analysis.status}", (28, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2)
        cv2.putText(frame, f"Risk: {analysis.risk_score:.0f}  Alerts: {analysis.alert_count}", (28, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (245, 245, 245), 2)
        cv2.putText(frame, f"EAR {analysis.ear:.3f}  MAR {analysis.mar:.3f}  Head {analysis.head_drop:.3f}", (28, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1)
        return frame

    def snapshot(self) -> dict[str, Any]:
        return {
            "risk_score": round(self.risk_score, 1),
            "alert_count": self.alert_count,
            "yawn_count": self.yawn_count,
            "closed_eye_frames": self.closed_eye_frames,
            "timestamp_ms": self.timestamp_ms,
        }
