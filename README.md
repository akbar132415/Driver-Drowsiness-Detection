# Real-Time Driver Drowsiness Detection and Alerting

Computer vision operations system with separate top navigation for driver fatigue monitoring and USDOT-style license-plate scanning. The monitoring workspace analyzes eye closure, yawning, head position, and inattentiveness, while the USDOT workspace recognizes and audits confirmed plate scans.

## Features

- Real-time webcam monitoring with MediaPipe Face Landmarker.
- Demo modes for uploaded videos, saved video files, local webcams, and remote/IP camera streams.
- Eye Aspect Ratio detection for prolonged eye closure.
- Mouth Aspect Ratio detection for yawning and frequent yawning.
- Head-drop proxy for nodding behavior.
- Inattentiveness alert when the driver face is missing or the camera is obstructed.
- Risk score, severity level, recommendations, live signal charts, session summary, and event history.
- Local CSV audit log plus JSONL dispatcher alert log.
- Automatic alert snapshots saved for review.
- Optional webhook forwarding with `DISPATCH_WEBHOOK_URL`.
- Separate USDOT plate-recognition workspace using OpenCV and EasyOCR.
- Plate confidence scoring, duplicate suppression, snapshots, and CSV scan history.

## Run

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

The app expects the MediaPipe model at `models/face_landmarker.task`, which is already included in this project.

## Using The Dashboard

Choose either `Monitoring` or `USDOT` from the top navigation, then configure that workspace's source in the sidebar:

- `Local webcam`: use camera index `0` for the built-in camera, or `1` for the next connected camera.
- `Remote/IP camera`: paste an RTSP or HTTP camera stream URL.
- `Upload demo video`: upload a `.mp4`, `.mov`, `.avi`, or `.mkv` clip for reliable demos.
- `Video file path`: paste a local path to a saved video.

Then turn on the camera toggle for the selected workspace.

The dashboard shows:

- live annotated feed
- risk score, eye closure time, EAR, MAR, yawns, and alerts
- live signal trends for risk, EAR, and MAR
- session summary
- latest alert snapshot
- recent event history

## Alert Outputs

- `logs/events.csv`: structured event history for the dashboard and audit trail.
- `logs/dispatcher_alerts.jsonl`: one JSON object per dispatcher alert.
- `snapshots/`: saved alert frames.
- `logs/usdot_plate_scans.csv`: confirmed plate scan audit history.
- `snapshots/usdot/`: annotated plate scan snapshots.

To forward alerts to an external dispatcher service:

```bash
export DISPATCH_WEBHOOK_URL="https://your-dispatch-service.example/alerts"
streamlit run dashboard.py
```

## Project Structure

- `dashboard.py`: top-level Streamlit navigation.
- `monitoring_page.py`: existing driver-monitoring command center.
- `usdot_page.py`: USDOT-style license-plate scanning workspace.
- `license_plate_detector.py`: OpenCV candidate detection and EasyOCR recognition.
- `drowsiness_monitor/detector.py`: detection state machine and alert generation.
- `drowsiness_monitor/geometry.py`: EAR, MAR, and head-position measurements.
- `drowsiness_monitor/event_log.py`: CSV event logging.
- `drowsiness_monitor/notifications.py`: local JSONL alert log and optional webhook.
- `tests/test_monitor_logic.py`: core alerting and recovery logic tests.

## Test

```bash
python -m unittest discover -s tests
```
