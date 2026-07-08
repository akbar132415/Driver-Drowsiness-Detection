from pathlib import Path
import html
import tempfile
import time

import cv2
import pandas as pd
import streamlit as st

from license_plate_detector import LicensePlateDetector, easyocr


SCAN_LOG_PATH = Path("logs/usdot_plate_scans.csv")
SNAPSHOT_DIR = Path("snapshots/usdot")
SCAN_COLUMNS = [
    "timestamp",
    "plate",
    "confidence",
    "camera_name",
    "camera_location",
    "source_mode",
    "snapshot_path",
]


st.markdown(
    """
    <style>
    :root {
        --bg: #eef2f6;
        --ink: #17202a;
        --muted: #64748b;
        --panel: #ffffff;
        --line: #cbd5e1;
        --navy: #071b3a;
        --navy2: #0f2f5f;
        --green: #13795b;
        --cyan: #0e7490;
        --amber: #b7791f;
    }
    html, body, .stApp { background: var(--bg) !important; color: var(--ink) !important; }
    .block-container { padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1540px; }
    .block-container p,
    .block-container label,
    .block-container h1,
    .block-container h2,
    .block-container h3,
    .block-container [data-testid="stText"] { color: var(--ink) !important; }
    h1, h2, h3 { letter-spacing: 0; }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] * { color: var(--ink) !important; }
    input, textarea, select {
        background: #ffffff !important;
        color: var(--ink) !important;
        border-color: var(--line) !important;
    }
    .cscs-topbar {
        background: linear-gradient(135deg, var(--navy) 0%, #123865 100%);
        color: white;
        min-height: 112px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 18px;
        padding: 22px 28px;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.22);
        margin: 8px 0 18px;
    }
    .cscs-topbar, .cscs-topbar * { color: white !important; }
    .brand-lockup { display: flex; align-items: center; gap: 14px; min-width: 0; }
    .brand-mark {
        border: 2px solid white;
        border-radius: 6px;
        padding: 8px 12px;
        font-weight: 800;
        letter-spacing: 1px;
    }
    .brand-title { font-size: 1.55rem; font-weight: 800; line-height: 1.25; }
    .brand-subtitle { font-size: 0.9rem; opacity: 0.88; margin-top: 6px; }
    .system-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 999px;
        padding: 7px 12px;
        font-size: 0.84rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .camera-heading {
        color: var(--navy);
        font-size: 1.15rem;
        font-weight: 800;
        line-height: 1.25;
        margin: 2px 0 0;
    }
    .camera-meta { color: var(--muted); font-size: 0.92rem; margin: 2px 0 10px; }
    .feed-frame {
        background: #0b1220;
        border: 1px solid #13233a;
        border-radius: 8px;
        padding: 10px;
        min-height: 420px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .standby-frame {
        width: 100%;
        min-height: 410px;
        border: 1px dashed #486581;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #d8e4f0;
        text-align: center;
        background: radial-gradient(circle at center, #172a46 0%, #0b1220 60%);
    }
    .standby-title { font-size: 1.35rem; font-weight: 800; margin-bottom: 6px; }
    .standby-copy { color: #b8c7d9; font-size: 0.95rem; }
    .status-strip {
        border: 1px solid var(--line);
        border-left: 6px solid var(--cyan);
        background: var(--panel);
        border-radius: 8px;
        padding: 14px 16px;
        margin: 8px 0 14px;
    }
    .status-strip.confirmed { border-left-color: var(--green); }
    .status-title { font-size: 1.1rem; font-weight: 800; margin-bottom: 4px; }
    .status-copy { color: var(--muted); margin: 0; }
    [data-testid="metric-container"],
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 2px solid #b8c4d3;
        border-left: 5px solid var(--cyan);
        border-radius: 8px;
        padding: 13px 15px;
        box-shadow: 0 2px 5px rgba(7, 27, 58, 0.10);
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: var(--navy) !important;
        font-weight: 850 !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #334155 !important;
        font-weight: 800 !important;
    }
    div[data-testid="stCheckbox"] label p {
        color: var(--navy) !important;
        font-size: 1.02rem;
        font-weight: 800;
        white-space: nowrap;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Plate Camera"]) > div:first-child {
        background: #475569 !important;
        border: 2px solid #1e293b !important;
        box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px #94a3b8 !important;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Plate Camera"]:checked) > div:first-child {
        background: var(--green) !important;
        border-color: #0b513d !important;
        box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px #6ee7b7 !important;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Plate Camera"]) > div:first-child > div {
        background: #ffffff !important;
    }
    .block-container [data-testid="stButton"] button {
        background: #ffffff !important;
        color: var(--navy) !important;
        border: 1px solid #aebacc !important;
        border-radius: 6px !important;
        font-weight: 750 !important;
        min-height: 2.35rem !important;
    }
    .block-container [data-testid="stButton"] button:hover {
        background: #eef5ff !important;
        border-color: var(--navy2) !important;
    }
    .block-container [data-testid="stButton"] button * { color: inherit !important; }
    @media (max-width: 900px) {
        .cscs-topbar { align-items: flex-start; flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def write_uploaded_video(uploaded_file) -> str:
    upload_dir = Path(tempfile.gettempdir()) / "driver_drowsiness_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(
        char if char.isalnum() or char in ("-", "_", ".") else "_"
        for char in uploaded_file.name
    )
    path = upload_dir / f"usdot_{safe_name}"
    path.write_bytes(uploaded_file.getbuffer())
    return str(path)


def camera_settings() -> tuple[str, int | str | None, str, str, bool, float, int]:
    with st.sidebar:
        st.header("USDOT Camera Setup")
        camera_name = st.text_input("Plate Camera Name", value="Entry Camera")
        camera_location = st.text_input("Plate Camera Location", value="Vehicle Checkpoint")
        source_mode = st.radio(
            "Plate Camera Source",
            ["Local webcam", "Remote/IP camera", "Upload demo video", "Video file path"],
        )
        camera_source: int | str | None = None
        loop_video = False
        if source_mode == "Local webcam":
            camera_source = int(
                st.number_input(
                    "Plate Camera Index",
                    min_value=0,
                    max_value=8,
                    value=0,
                    step=1,
                    help="Usually 0 is the built-in webcam; 1 is the next connected camera.",
                )
            )
        elif source_mode == "Remote/IP camera":
            camera_source = st.text_input(
                "RTSP/HTTP Plate Camera URL",
                placeholder="rtsp://user:pass@host:554/stream1",
            )
        elif source_mode == "Upload demo video":
            uploaded_file = st.file_uploader(
                "Plate Demo Video",
                type=["mp4", "mov", "avi", "mkv"],
            )
            if uploaded_file is not None:
                camera_source = write_uploaded_video(uploaded_file)
            loop_video = st.checkbox("Loop plate video", value=True)
        else:
            camera_source = st.text_input(
                "Plate Video Path",
                placeholder="/Users/you/Desktop/plates.mp4",
            )
            loop_video = st.checkbox("Loop plate video", value=True)

        st.header("Recognition Settings")
        confidence_threshold = st.slider(
            "Minimum OCR Confidence",
            0.40,
            0.95,
            0.64,
            0.01,
        )
        scan_cooldown = st.slider(
            "Duplicate Scan Cooldown",
            1,
            30,
            8,
            1,
            help="Seconds before the same plate can be logged again.",
        )
        st.caption("Plate OCR expects a clear, mostly horizontal seven-character plate.")

    return (
        source_mode,
        camera_source,
        camera_name,
        camera_location,
        loop_video,
        confidence_threshold,
        scan_cooldown,
    )


def read_scans() -> pd.DataFrame:
    if not SCAN_LOG_PATH.exists() or SCAN_LOG_PATH.stat().st_size == 0:
        return pd.DataFrame(columns=SCAN_COLUMNS)
    try:
        return pd.read_csv(SCAN_LOG_PATH)
    except (pd.errors.ParserError, OSError):
        return pd.DataFrame(columns=SCAN_COLUMNS)


def save_plate_scan(
    frame,
    detection: dict,
    camera_name: str,
    camera_location: str,
    source_mode: str,
) -> dict:
    timestamp = pd.Timestamp.now()
    safe_plate = "".join(char for char in detection["plate"] if char.isalnum()) or "unknown"
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_path = SNAPSHOT_DIR / f"{safe_plate}_{timestamp.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
    cv2.imwrite(str(snapshot_path), frame)

    row = {
        "timestamp": timestamp.isoformat(timespec="seconds"),
        "plate": detection["plate"],
        "confidence": round(float(detection["confidence"]), 4),
        "camera_name": camera_name,
        "camera_location": camera_location,
        "source_mode": source_mode,
        "snapshot_path": str(snapshot_path),
    }
    SCAN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not SCAN_LOG_PATH.exists() or SCAN_LOG_PATH.stat().st_size == 0
    pd.DataFrame([row], columns=SCAN_COLUMNS).to_csv(
        SCAN_LOG_PATH,
        mode="a",
        header=write_header,
        index=False,
    )
    return row


def reset_usdot_session() -> None:
    for key in (
        "usdot_detector",
        "usdot_detector_settings",
        "usdot_last_seen",
        "usdot_session_plates",
        "usdot_last_scan",
        "usdot_last_snapshot",
    ):
        st.session_state.pop(key, None)


(
    source_mode,
    camera_source,
    camera_name,
    camera_location,
    loop_video,
    confidence_threshold,
    scan_cooldown,
) = camera_settings()

st.session_state.setdefault("usdot_last_seen", {})
st.session_state.setdefault("usdot_session_plates", set())
st.session_state.setdefault("usdot_last_scan", None)
st.session_state.setdefault("usdot_last_snapshot", "")

st.markdown(
    f"""
    <div class="cscs-topbar">
        <div class="brand-lockup">
            <div class="brand-mark">CSCS</div>
            <div>
                <div class="brand-title">USDOT Plate Intelligence</div>
                <div class="brand-subtitle">License Plate Recognition + Scan Audit Dashboard</div>
            </div>
        </div>
        <div class="system-pill">{html.escape(camera_name)} · {html.escape(camera_location)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

camera_title, camera_controls = st.columns([4, 2.2])
with camera_title:
    st.markdown('<div class="camera-heading">Live Plate Camera</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="camera-meta">{html.escape(source_mode)} &nbsp;·&nbsp; '
        f'Source {html.escape(str(camera_source if camera_source not in ("", None) else "not selected"))}</div>',
        unsafe_allow_html=True,
    )
with camera_controls:
    toggle_col, reset_col = st.columns([1, 1])
    start_scanning = toggle_col.toggle(
        "Plate Camera",
        value=False,
        key="usdot_camera_enabled",
        help="Turn license-plate recognition on or off.",
    )
    if reset_col.button("Reset", width="stretch", help="Reset the USDOT scan session"):
        reset_usdot_session()
        st.rerun()

status_placeholder = st.empty()
metric_placeholders = []
if start_scanning:
    metric_cols = st.columns(4)
    metric_placeholders = [column.empty() for column in metric_cols]
feed_placeholder = st.empty()
detail_left, detail_right = st.columns([1.35, 1])
latest_placeholder = detail_left.empty()
snapshot_placeholder = detail_right.empty()
history_placeholder = st.empty()

scans = read_scans()

if not start_scanning:
    status_placeholder.markdown(
        """
        <div class="status-strip">
            <div class="status-title">Plate Scanner Standby</div>
            <p class="status-copy">Choose a camera source, then turn on the plate camera.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    feed_placeholder.markdown(
        """
        <div class="feed-frame">
            <div class="standby-frame">
                <div>
                    <div class="standby-title">USDOT Camera Standby</div>
                    <div class="standby-copy">Confirmed plate reads will be logged with confidence and snapshots.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not scans.empty:
        with history_placeholder.container():
            st.subheader("Plate Scan History")
            st.dataframe(
                scans[[column for column in SCAN_COLUMNS if column in scans.columns]]
                .tail(20)
                .sort_index(ascending=False),
                width="stretch",
                hide_index=True,
            )
    st.stop()

if camera_source in ("", None):
    st.error("Choose a valid plate camera or video source before starting recognition.")
    st.stop()

if easyocr is None:
    st.error(
        "EasyOCR is not installed, so plate text cannot be recognized. "
        "Install the project requirements and restart the app."
    )
    st.stop()

detector_settings = {
    "min_ocr_confidence": confidence_threshold,
    "min_consensus_confidence": confidence_threshold,
}
if (
    "usdot_detector" not in st.session_state
    or st.session_state.get("usdot_detector_settings") != detector_settings
):
    with st.spinner("Loading the plate recognition model..."):
        st.session_state.usdot_detector = LicensePlateDetector(detector_settings)
    st.session_state.usdot_detector_settings = detector_settings

detector: LicensePlateDetector = st.session_state.usdot_detector
capture = cv2.VideoCapture(camera_source)
if not capture.isOpened():
    st.error(f"Unable to open plate camera source {camera_source}.")
    st.stop()

try:
    while start_scanning:
        success, frame = capture.read()
        if not success:
            if loop_video:
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            st.warning("The video ended or the plate camera frame could not be read.")
            break

        annotated, detections = detector.process(frame)
        now = time.time()
        confirmed = []
        for detection in detections:
            if detection["confidence"] < confidence_threshold:
                continue
            plate = detection["plate"]
            last_seen = st.session_state.usdot_last_seen.get(plate, 0.0)
            if now - last_seen < scan_cooldown:
                continue
            scan = save_plate_scan(
                annotated,
                detection,
                camera_name,
                camera_location,
                source_mode,
            )
            st.session_state.usdot_last_seen[plate] = now
            st.session_state.usdot_session_plates.add(plate)
            st.session_state.usdot_last_scan = scan
            st.session_state.usdot_last_snapshot = scan["snapshot_path"]
            confirmed.append(scan)

        candidate_count = len(detector.last_candidates)
        session_scan_count = len(st.session_state.usdot_last_seen)
        latest_scan = st.session_state.usdot_last_scan

        status_class = "confirmed" if confirmed else ""
        status_title = (
            f"Plate Confirmed · {confirmed[-1]['plate']}"
            if confirmed
            else "Scanning for License Plates"
        )
        status_copy = (
            f"OCR confidence {float(confirmed[-1]['confidence']):.0%}; scan saved to the audit log."
            if confirmed
            else "Keep the plate level, well lit, and large enough to read."
        )
        status_placeholder.markdown(
            f"""
            <div class="status-strip {status_class}">
                <div class="status-title">{html.escape(status_title)}</div>
                <p class="status-copy">{html.escape(status_copy)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_placeholders[0].metric("Plate Candidates", candidate_count)
        metric_placeholders[1].metric("Confirmed Scans", session_scan_count)
        metric_placeholders[2].metric(
            "Unique Plates",
            len(st.session_state.usdot_session_plates),
        )
        metric_placeholders[3].metric(
            "Latest Confidence",
            f"{float(latest_scan['confidence']):.0%}" if latest_scan else "—",
        )

        rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        feed_placeholder.image(rgb_frame, channels="RGB", width="stretch")

        with latest_placeholder.container():
            st.subheader("Latest Confirmed Scan")
            if latest_scan:
                st.metric("Plate", latest_scan["plate"])
                st.write(f"**Timestamp:** {latest_scan['timestamp']}")
                st.write(f"**Confidence:** {float(latest_scan['confidence']):.1%}")
                st.write(f"**Camera:** {latest_scan['camera_name']} · {latest_scan['camera_location']}")
            else:
                st.info("No confirmed plate has been scanned in this session.")

        with snapshot_placeholder.container():
            st.subheader("Latest Plate Snapshot")
            snapshot_path = st.session_state.usdot_last_snapshot
            if snapshot_path and Path(snapshot_path).exists():
                st.image(snapshot_path, width="stretch")
                st.caption(Path(snapshot_path).name)
            else:
                st.info("A snapshot will appear after the first confirmed plate.")

        scans = read_scans()
        if not scans.empty:
            with history_placeholder.container():
                st.subheader("Plate Scan History")
                st.dataframe(
                    scans[[column for column in SCAN_COLUMNS if column in scans.columns]]
                    .tail(20)
                    .sort_index(ascending=False),
                    width="stretch",
                    hide_index=True,
                )

        time.sleep(0.05)
finally:
    capture.release()
