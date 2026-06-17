import unittest

from drowsiness_monitor.config import MonitorConfig
from drowsiness_monitor.detector import DriverMonitor


class DummyLogger:
    def __init__(self):
        self.rows = []

    def append(self, *args):
        self.rows.append(args)


class DummyNotifier:
    def __init__(self):
        self.payloads = []

    def send(self, payload):
        self.payloads.append(payload)


def build_monitor(config=None):
    monitor = DriverMonitor.__new__(DriverMonitor)
    monitor.config = config or MonitorConfig(target_fps=10, closed_eye_seconds=0.3, alert_cooldown_seconds=0.1)
    monitor.event_logger = DummyLogger()
    monitor.notifier = DummyNotifier()
    monitor.timestamp_ms = 0
    monitor.closed_eye_frames = 0
    monitor.yawn_frames = 0
    monitor.head_drop_frames = 0
    monitor.no_face_frames = 0
    monitor.recovery_frames = 0
    monitor.yawn_count = 0
    monitor.alert_count = 0
    monitor.risk_score = 54.0
    monitor.alert_active = False
    monitor.last_alert_timestamp_ms = -10_000_000
    monitor.yawn_timestamps = []
    return monitor


class MonitorLogicTests(unittest.TestCase):
    def test_prolonged_eye_closure_creates_alert(self):
        monitor = build_monitor()

        for _ in range(4):
            monitor.timestamp_ms += 100
            analysis = monitor._update_state(ear=0.10, mar=0.20, head_drop=0.50)

        self.assertEqual(analysis.status, "DROWSINESS ALERT")
        self.assertIn("Prolonged eye closure", analysis.active_signals)
        self.assertEqual(monitor.alert_count, 1)
        self.assertEqual(len(monitor.notifier.payloads), 1)

    def test_risk_decays_when_driver_is_normal(self):
        monitor = build_monitor()
        monitor.risk_score = 10.0
        monitor.timestamp_ms += 100

        analysis = monitor._update_state(ear=0.25, mar=0.20, head_drop=0.50)

        self.assertEqual(analysis.status, "AWAKE")
        self.assertLess(analysis.risk_score, 10.0)

    def test_no_face_escalates_to_inattentive_alert(self):
        config = MonitorConfig(target_fps=10, inattentive_seconds=0.2, alert_cooldown_seconds=0.1)
        monitor = build_monitor(config)

        for _ in range(3):
            monitor.timestamp_ms += 100
            analysis = monitor._handle_no_face()

        self.assertEqual(analysis.status, "NO FACE")
        self.assertIn("Driver inattentive or camera obstructed", analysis.active_signals)
        self.assertEqual(monitor.alert_count, 1)


if __name__ == "__main__":
    unittest.main()
