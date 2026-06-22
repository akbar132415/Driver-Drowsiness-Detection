from pathlib import Path
import html
import json
import os
import tempfile
import time
import urllib.request

import cv2
import pandas as pd
import streamlit as st

from drowsiness_monitor import DriverMonitor, MonitorConfig


st.set_page_config(
    page_title="Driver Drowsiness Command Center",
    page_icon="DD",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #eef2f6;
        --ink: #17202a;
        --muted: #64748b;
        --panel: #ffffff;
        --line: #d7dee8;
        --navy: #071b3a;
        --navy2: #0f2f5f;
        --green: #13795b;
        --amber: #b7791f;
        --red: #b42318;
        --cyan: #0e7490;
    }
    html, body, .stApp { background: var(--bg) !important; color: var(--ink) !important; }
    .block-container { padding-top: 1.45rem; padding-bottom: 2rem; max-width: 1540px; }
    .block-container p,
    .block-container label,
    .block-container h1,
    .block-container h2,
    .block-container h3,
    .block-container .stMarkdown,
    .block-container [data-testid="stText"] {
        color: var(--ink) !important;
    }
    h1, h2, h3 { letter-spacing: 0; }
    [data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
    [data-testid="stSidebar"] * { color: var(--ink) !important; }
    input, textarea, select {
        background: #ffffff !important;
        color: var(--ink) !important;
        border-color: var(--line) !important;
    }
    button[data-testid="stNumberInputStepUp"],
    button[data-testid="stNumberInputStepDown"] {
        background: #ffffff !important;
        color: var(--navy) !important;
        border: 1px solid #94a3b8 !important;
    }
    button[data-testid="stNumberInputStepUp"] svg,
    button[data-testid="stNumberInputStepDown"] svg {
        color: var(--navy) !important;
        fill: var(--navy) !important;
        stroke: var(--navy) !important;
    }
    input::placeholder, textarea::placeholder { color: var(--muted) !important; opacity: 1 !important; }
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
        overflow: visible;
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
    .brand-title { font-size: 1.55rem; font-weight: 800; line-height: 1.25; padding-top: 2px; }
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
    .workspace-grid {
        display: grid;
        grid-template-columns: 1.9fr 1fr;
        gap: 16px;
        align-items: start;
    }
    .section-panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 16px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
        margin-bottom: 14px;
    }
    .control-panel {
        background: white;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
        box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
    }
    .control-title {
        font-size: 1.05rem;
        font-weight: 800;
        color: var(--navy);
        margin-bottom: 4px;
    }
    .control-copy {
        color: var(--muted);
        font-size: 0.92rem;
        margin-bottom: 10px;
    }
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
    .panel-title {
        color: var(--navy);
        font-weight: 800;
        font-size: 1.05rem;
        margin-bottom: 10px;
    }
    [data-testid="metric-container"],
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 2px solid #b8c4d3;
        border-left: 5px solid var(--cyan);
        border-radius: 8px;
        padding: 13px 15px;
        box-shadow: 0 2px 5px rgba(7, 27, 58, 0.10);
    }
    [data-testid="metric-container"] [data-testid="stMetricLabel"],
    [data-testid="metric-container"] [data-testid="stMetricValue"],
    [data-testid="metric-container"] [data-testid="stMetricDelta"],
    [data-testid="metric-container"] [data-testid="stMetricValue"] *,
    [data-testid="stMetric"] [data-testid="stMetricLabel"],
    [data-testid="stMetric"] [data-testid="stMetricValue"],
    [data-testid="stMetric"] [data-testid="stMetricDelta"],
    [data-testid="stMetric"] [data-testid="stMetricValue"] * {
        color: var(--ink) !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"],
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: var(--navy) !important;
        font-size: 1.85rem !important;
        font-weight: 850 !important;
        line-height: 1.1 !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricLabel"],
    [data-testid="metric-container"] [data-testid="stMetricLabel"] *,
    [data-testid="stMetric"] [data-testid="stMetricLabel"],
    [data-testid="stMetric"] [data-testid="stMetricLabel"] * {
        color: #334155 !important;
        font-size: 0.9rem !important;
        font-weight: 800 !important;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Camera"]) > div:first-child {
        background: #475569 !important;
        border: 2px solid #1e293b !important;
        box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px #94a3b8 !important;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Camera"]:checked) > div:first-child {
        background: var(--green) !important;
        border-color: #0b513d !important;
        box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px #6ee7b7 !important;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Camera"]) > div:first-child > div {
        background: #ffffff !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.35) !important;
    }
    div[data-testid="stCheckbox"] label:has(input[aria-label="Camera"]) p {
        color: var(--navy) !important;
        font-size: 1.05rem !important;
    }
    .status-strip {
        border: 1px solid var(--line);
        border-left: 6px solid var(--green);
        background: var(--panel);
        border-radius: 8px;
        padding: 14px 16px;
        margin: 8px 0 14px;
    }
    .status-strip.medium { border-left-color: var(--amber); }
    .status-strip.high, .status-strip.critical { border-left-color: var(--red); }
    .status-title { font-size: 1.1rem; font-weight: 700; margin-bottom: 4px; }
    .status-copy { color: var(--muted); margin: 0; }
    .summary-box {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 14px 16px;
        margin: 0 0 14px;
    }
    .summary-box h3 {
        color: var(--navy);
        font-size: 1.0rem;
        margin: 0 0 8px;
        font-weight: 800;
    }
    .summary-box p {
        font-size: 0.95rem;
        line-height: 1.45;
        margin: 0 0 8px;
    }
    .summary-box ul { margin: 8px 0 0 20px; padding: 0; }
    .summary-box li { margin: 4px 0; color: var(--ink); font-size: 0.94rem; line-height: 1.35; }
    .summary-label {
        color: var(--navy) !important;
        font-weight: 800;
    }
    .auto-dispatch-box {
        background: #f8fafc;
        border: 1px solid var(--line);
        border-left: 5px solid var(--cyan);
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 12px;
    }
    .auto-dispatch-box strong { color: var(--navy) !important; }
    .dispatch-note {
        color: var(--muted);
        font-size: 0.9rem;
        margin-top: 4px;
    }
    .camera-meta {
        color: var(--muted);
        font-size: 0.92rem;
        margin: 2px 0 10px;
    }
    .camera-heading {
        color: var(--navy);
        font-size: 1.15rem;
        font-weight: 800;
        line-height: 1.25;
        margin: 2px 0 0;
    }
    .snapshot-thumb {
        border: 1px solid var(--line);
        border-radius: 6px;
        max-width: 100%;
    }
    div[data-testid="stCheckbox"] label p {
        font-size: 1.02rem;
        font-weight: 800;
        color: var(--navy);
        white-space: nowrap;
    }
    .block-container [data-testid="stButton"] button {
        background: #ffffff !important;
        color: var(--navy) !important;
        border: 1px solid #aebacc !important;
        border-radius: 6px !important;
        font-weight: 750 !important;
        min-height: 2.35rem !important;
        white-space: normal !important;
        line-height: 1.15 !important;
    }
    .block-container [data-testid="stButton"] button:hover {
        background: #eef5ff !important;
        color: var(--navy) !important;
        border-color: var(--navy2) !important;
    }
    .block-container [data-testid="stButton"] button[kind="primary"],
    .block-container [data-testid="stButton"] button[data-testid="baseButton-primary"] {
        background: var(--navy2) !important;
        color: #ffffff !important;
        border-color: var(--navy2) !important;
    }
    .block-container [data-testid="stButton"] button * { color: inherit !important; }
    @media (max-width: 900px) {
        .cscs-topbar { align-items: flex-start; flex-direction: column; }
        .workspace-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def severity_class(severity: str) -> str:
    return severity.lower() if severity else "low"


def write_uploaded_video(uploaded_file) -> str:
    upload_dir = Path(tempfile.gettempdir()) / "driver_drowsiness_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = "".join(char if char.isalnum() or char in ("-", "_", ".") else "_" for char in uploaded_file.name)
    path = upload_dir / safe_name
    path.write_bytes(uploaded_file.getbuffer())
    return str(path)


def build_config() -> tuple[MonitorConfig, str, bool]:
    with st.sidebar:
        st.header("Camera Setup")
        driver_id = st.text_input("Driver ID", value="DRIVER-001")
        vehicle_id = st.text_input("Vehicle ID", value="TRUCK-001")
        camera_name = st.text_input("Camera Name", value="Cabin Camera")
        camera_location = st.text_input("Camera Location", value="Driver Cabin")
        source_mode = st.radio(
            "Camera Source",
            ["Local webcam", "Remote/IP camera", "Upload demo video", "Video file path"],
            horizontal=False,
        )
        camera_index = 0
        camera_source: int | str | None = None
        loop_video = False
        if source_mode == "Local webcam":
            camera_index = st.number_input(
                "Camera Index",
                min_value=0,
                max_value=8,
                value=0,
                step=1,
                help="Usually 0 is the built-in webcam; 1 is the next connected camera.",
            )
        else:
            if source_mode == "Remote/IP camera":
                camera_source = st.text_input("RTSP/HTTP camera URL", placeholder="rtsp://user:pass@host:554/stream")
            elif source_mode == "Upload demo video":
                uploaded_file = st.file_uploader("Demo Video", type=["mp4", "mov", "avi", "mkv"])
                if uploaded_file is not None:
                    camera_source = write_uploaded_video(uploaded_file)
                    camera_name = "Uploaded Demo Video"
                loop_video = st.checkbox("Loop video when it ends", value=True)
            else:
                camera_source = st.text_input("Video Path", placeholder="/Users/you/Desktop/demo.mp4")
                loop_video = st.checkbox("Loop video when it ends", value=True)

        st.header("Detection Thresholds")
        ear_threshold = st.slider("Eye Closure Threshold", 0.10, 0.30, 0.17, 0.01)
        closed_eye_seconds = st.slider("Closed Eye Alert Seconds", 0.5, 5.0, 2.0, 0.25)
        mar_threshold = st.slider("Yawn Threshold", 0.25, 0.80, 0.46, 0.01)
        yawn_seconds = st.slider("Yawn Hold Seconds", 0.3, 3.0, 1.0, 0.1)
        head_drop_threshold = st.slider("Head Drop Threshold", 0.45, 0.85, 0.66, 0.01)
        inattentive_seconds = st.slider("No Face Alert Seconds", 1.0, 8.0, 2.5, 0.5)

        st.header("Dispatch")
        st.caption("Set DISPATCH_WEBHOOK_URL to forward JSON alerts to an external service.")

    return MonitorConfig(
        driver_id=driver_id,
        vehicle_id=vehicle_id,
        camera_index=int(camera_index),
        camera_source=camera_source,
        camera_name=camera_name,
        camera_location=camera_location,
        ear_threshold=ear_threshold,
        closed_eye_seconds=closed_eye_seconds,
        mar_threshold=mar_threshold,
        yawn_seconds=yawn_seconds,
        head_drop_threshold=head_drop_threshold,
        inattentive_seconds=inattentive_seconds,
    ), source_mode, loop_video


def read_events(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.ParserError:
        return pd.DataFrame()


def read_dispatch_alerts(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    alerts = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return alerts[-20:]


def recent_events(events: pd.DataFrame, minutes: int) -> pd.DataFrame:
    if events.empty or "timestamp" not in events.columns:
        return pd.DataFrame()
    event_copy = events.copy()
    event_copy["timestamp_dt"] = pd.to_datetime(event_copy["timestamp"], errors="coerce")
    cutoff = pd.Timestamp.now() - pd.Timedelta(minutes=minutes)
    return event_copy[event_copy["timestamp_dt"] >= cutoff].sort_values("timestamp_dt", ascending=False)


def events_for_prompt(events: pd.DataFrame, minutes: int) -> list[dict]:
    recent = recent_events(events, minutes)
    if recent.empty:
        return []
    prompt_cols = [
        column for column in ["timestamp", "event_type", "severity", "risk_score", "ear", "mar", "head_drop", "details"]
        if column in recent.columns
    ]
    return recent[prompt_cols].head(20).fillna("").to_dict(orient="records")


def local_ai_summary(events: pd.DataFrame, minutes: int) -> str:
    recent = recent_events(events, minutes)
    if recent.empty:
        return (
            f"Situation: No safety events were logged in the last {minutes} minutes.\n"
            "Risk: Normal monitoring state.\n"
            "Recent Details:\n"
            "- No drowsiness, yawning, head-down, or inattentive events were recorded.\n"
            "Recommended Action: Continue routine monitoring."
        )

    event_counts = recent["event_type"].fillna("EVENT").value_counts().to_dict() if "event_type" in recent else {}
    latest = recent.iloc[0]
    avg_risk = recent["risk_score"].mean() if "risk_score" in recent else 0
    max_risk = recent["risk_score"].max() if "risk_score" in recent else 0
    top_details = []
    for _, row in recent.head(4).iterrows():
        detail = row.get("details", "")
        event_type = row.get("event_type", "EVENT")
        severity = row.get("severity", "UNKNOWN")
        timestamp = row.get("timestamp", "")
        risk = row.get("risk_score", "")
        top_details.append(
            f"{timestamp}: {event_type} ({severity}, risk {risk})"
            f"{' - ' + str(detail) if pd.notna(detail) and str(detail) else ''}"
        )

    action = "Continue monitoring."
    if str(latest.get("severity", "")).upper() in {"HIGH", "CRITICAL"} or max_risk >= 55:
        action = "Dispatcher should contact the driver and confirm whether a break is needed."
    if max_risk >= 80:
        action = "Dispatcher should escalate and advise the driver to pull over safely."

    return (
        f"Situation: {len(recent)} event(s) occurred in the last {minutes} minutes. "
        f"The latest event was {latest.get('event_type', 'EVENT')}.\n"
        f"Risk: Average risk {avg_risk:.1f}; peak risk {max_risk:.1f}. Event mix: {event_counts}.\n"
        "Recent Details:\n"
        + "\n".join(f"- {detail}" for detail in top_details[:4])
        + f"\nRecommended Action: {action}"
    )


def openai_summary(events: pd.DataFrame, minutes: int) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    records = events_for_prompt(events, minutes)
    if not records:
        return local_ai_summary(events, minutes)

    payload = {
        "model": os.getenv("OPENAI_SUMMARY_MODEL", "gpt-4.1-mini"),
        "input": [
            {
                "role": "system",
                "content": (
                    "You summarize driver safety monitoring events for a dispatcher. "
                    "Use exactly this format with short plain-language bullets: "
                    "Situation:, Risk:, Recent Details:, Recommended Action:. "
                    "Avoid raw Python dictionaries and avoid long paragraphs."
                ),
            },
            {
                "role": "user",
                "content": f"Summarize these events from the last {minutes} minutes:\n{json.dumps(records, indent=2)}",
            },
        ],
    }
    request = urllib.request.Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
        output = data.get("output", [])
        parts = []
        for item in output:
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    parts.append(content.get("text", ""))
        return "\n".join(part for part in parts if part).strip() or None
    except Exception:
        return None


def ai_summary(events: pd.DataFrame, minutes: int) -> str:
    return openai_summary(events, minutes) or local_ai_summary(events, minutes)


def summary_box(summary: str, source: str) -> str:
    lines = [line.strip() for line in summary.splitlines() if line.strip()]
    html_parts = []
    in_list = False
    for line in lines:
        safe_line = html.escape(line)
        if line.startswith("- "):
            if not in_list:
                html_parts.append("<ul>")
                in_list = True
            html_parts.append(f"<li>{html.escape(line[2:])}</li>")
            continue
        if in_list:
            html_parts.append("</ul>")
            in_list = False
        if ":" in line:
            label, value = safe_line.split(":", 1)
            html_parts.append(f'<p><span class="summary-label">{label}:</span>{value}</p>')
        else:
            html_parts.append(f"<p>{safe_line}</p>")
    if in_list:
        html_parts.append("</ul>")
    return f"""
    <div class="summary-box">
        <h3>AI Safety Summary</h3>
        {''.join(html_parts)}
        <p class="dispatch-note">Source: {html.escape(source)}</p>
    </div>
    """


def summarize_events(events: pd.DataFrame, minutes: int) -> str:
    return summary_box(local_ai_summary(events, minutes), "local AI-style fallback")


def append_dispatch_action(config: MonitorConfig, action: str, note: str, risk_score: float | None = None) -> None:
    path = Path("logs/dispatch_actions.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "driver_id": config.driver_id,
        "vehicle_id": config.vehicle_id,
        "camera_name": config.camera_name,
        "camera_location": config.camera_location,
        "action": action,
        "risk_score": risk_score if risk_score is not None else "",
        "note": note,
    }
    write_header = not path.exists() or path.stat().st_size == 0
    pd.DataFrame([row]).to_csv(path, mode="a", header=write_header, index=False)


def save_snapshot(frame, config: MonitorConfig, label: str) -> str:
    snapshot_dir = Path(config.snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in label.lower())
    timestamp = pd.Timestamp.now().strftime("%Y-%m-%d_%H-%M-%S")
    path = snapshot_dir / f"{safe_label}_{timestamp}.jpg"
    cv2.imwrite(str(path), frame)
    return str(path)


def reset_session_state() -> None:
    for key in (
        "chart_rows",
        "session_start_time",
        "max_risk_score",
        "drowsy_frame_count",
        "processed_frame_count",
        "last_snapshot_alert_count",
        "last_snapshot_path",
        "last_auto_dispatch_alert_count",
        "ai_summary_text",
        "ai_summary_source",
    ):
        st.session_state.pop(key, None)


def ensure_session_state() -> None:
    st.session_state.setdefault("chart_rows", [])
    st.session_state.setdefault("session_start_time", pd.Timestamp.now())
    st.session_state.setdefault("max_risk_score", 0.0)
    st.session_state.setdefault("drowsy_frame_count", 0)
    st.session_state.setdefault("processed_frame_count", 0)
    st.session_state.setdefault("last_snapshot_alert_count", 0)
    st.session_state.setdefault("last_snapshot_path", "")
    st.session_state.setdefault("last_auto_dispatch_alert_count", 0)
    st.session_state.setdefault("ai_summary_text", "")
    st.session_state.setdefault("ai_summary_source", "not generated yet")


def update_session_metrics(analysis) -> None:
    st.session_state.processed_frame_count += 1
    st.session_state.max_risk_score = max(st.session_state.max_risk_score, analysis.risk_score)
    if analysis.status in {"DROWSINESS ALERT", "EYES CLOSED", "YAWNING", "HEAD DOWN", "NO FACE"}:
        st.session_state.drowsy_frame_count += 1

    elapsed_seconds = (pd.Timestamp.now() - st.session_state.session_start_time).total_seconds()
    st.session_state.chart_rows.append(
        {
            "Time": round(elapsed_seconds, 1),
            "Risk": analysis.risk_score,
            "EAR": round(analysis.ear * 100, 2),
            "MAR": round(analysis.mar * 100, 2),
        }
    )
    st.session_state.chart_rows = st.session_state.chart_rows[-180:]


def session_summary(analysis, config: MonitorConfig) -> dict[str, str]:
    elapsed = max((pd.Timestamp.now() - st.session_state.session_start_time).total_seconds(), 1)
    drowsy_seconds = st.session_state.drowsy_frame_count / max(config.target_fps, 1)
    return {
        "Session Time": f"{elapsed / 60:.1f} min",
        "Highest Risk": f"{st.session_state.max_risk_score:.0f}/100",
        "Drowsy Time": f"{drowsy_seconds:.1f}s",
        "Frames Analyzed": str(st.session_state.processed_frame_count),
    }


config, source_mode, loop_video = build_config()
ensure_session_state()

st.markdown(
    f"""
    <div class="cscs-topbar">
        <div class="brand-lockup">
            <div class="brand-mark">CSCS</div>
            <div>
                <div class="brand-title">Driver Vision Monitoring</div>
                <div class="brand-subtitle">Fatigue Detection + Dispatcher Alert Dashboard</div>
            </div>
        </div>
        <div class="system-pill">{config.camera_name} · {config.camera_location}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

camera_title, camera_controls = st.columns([4, 2.2])
with camera_title:
    st.markdown('<div class="camera-heading">Live Driver Camera</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="camera-meta">{config.driver_id} &nbsp;·&nbsp; {config.vehicle_id} &nbsp;·&nbsp; '
        f'{source_mode} &nbsp;·&nbsp; Source {config.resolved_camera_source}</div>',
        unsafe_allow_html=True,
    )
with camera_controls:
    camera_toggle_col, reset_col = st.columns([1, 1])
    start_monitoring = camera_toggle_col.toggle(
        "Camera",
        value=False,
        key="camera_enabled",
        help="Turn live camera monitoring on or off.",
    )
    if reset_col.button("Reset", width="stretch", help="Reset session metrics"):
        reset_session_state()
        st.rerun()

status_placeholder = st.empty()
metric_placeholders = []
if start_monitoring:
    metric_cols = st.columns(5)
    metric_placeholders = [column.empty() for column in metric_cols]
feed_container = st.empty()

events = read_events(Path(config.event_log_path))
dispatch_alerts = read_dispatch_alerts(Path(config.alert_log_path))
dispatch_left, dispatch_right = st.columns([1.2, 1])
with dispatch_left:
    st.markdown('<div class="control-panel">', unsafe_allow_html=True)
    st.subheader("AI Monitoring Summarizer")
    summary_minutes = st.slider("Summary Window", 1, 30, 5, 1)
    show_signal_chart = st.checkbox(
        "Show live signal graph",
        value=False,
        help="Optional diagnostic view. Leave off during demos for a steadier dashboard.",
    )
    if st.button("Generate AI Summary", type="primary", width="stretch"):
        summary_text = ai_summary(events, summary_minutes)
        st.session_state.ai_summary_text = summary_text
        st.session_state.ai_summary_source = "OpenAI API" if os.getenv("OPENAI_API_KEY") else "local AI-style fallback"
    summary_text = st.session_state.ai_summary_text or local_ai_summary(events, summary_minutes)
    summary_source = st.session_state.ai_summary_source if st.session_state.ai_summary_text else "local AI-style fallback"
    st.markdown(summary_box(summary_text, summary_source), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with dispatch_right:
    st.markdown('<div class="control-panel">', unsafe_allow_html=True)
    st.subheader("Automatic Dispatcher Alerting")
    if dispatch_alerts:
        latest_dispatch = dispatch_alerts[-1]
        st.markdown(
            f"""
            <div class="auto-dispatch-box">
                <strong>Last auto dispatch:</strong> {latest_dispatch.get('sent_at', 'unknown')}<br>
                <strong>Event:</strong> {latest_dispatch.get('event_type', 'alert')} · {latest_dispatch.get('severity', 'UNKNOWN')}<br>
                <strong>Risk:</strong> {latest_dispatch.get('risk_score', '')}<br>
                <strong>Recommended action:</strong> {latest_dispatch.get('recommendation', 'Contact driver if needed.')}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="auto-dispatch-box">
                <strong>No automatic dispatcher alerts yet.</strong><br>
                High-risk drowsiness events will be logged here automatically.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption("Set DISPATCH_WEBHOOK_URL to send automatic high-risk alerts to an external dispatcher endpoint.")
    st.subheader("Dispatcher Follow-up")
    dispatch_note = st.text_input("Dispatcher Note", placeholder="Optional note for the action log")
    action_cols = st.columns(2)
    if action_cols[0].button("Acknowledge Alert", width="stretch"):
        append_dispatch_action(config, "ACKNOWLEDGE_ALERT", dispatch_note)
        st.success("Dispatch action logged: acknowledge alert.")
    if action_cols[1].button("Contact Driver", width="stretch"):
        append_dispatch_action(config, "CONTACT_DRIVER", dispatch_note)
        st.success("Dispatch action logged: contact driver.")
    if action_cols[0].button("Request Break", width="stretch"):
        append_dispatch_action(config, "REQUEST_BREAK", dispatch_note)
        st.success("Dispatch action logged: request break.")
    if action_cols[1].button("Escalate", width="stretch"):
        append_dispatch_action(config, "ESCALATE_TO_SUPERVISOR", dispatch_note)
        st.success("Dispatch action logged: escalate.")
    st.markdown(
        '<div class="dispatch-note">Follow-up actions are saved to logs/dispatch_actions.csv. Automatic high-risk alerts are saved to logs/dispatcher_alerts.jsonl.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

insight_left, insight_right = st.columns([1.25, 1])
signals_placeholder = insight_left.empty()
chart_placeholder = insight_left.empty()
live_summary_placeholder = insight_left.empty()
summary_placeholder = insight_right.empty()
snapshot_placeholder = insight_right.empty()
events_placeholder = st.empty()

if "monitor" not in st.session_state or st.session_state.get("config") != config:
    st.session_state.config = config
    st.session_state.monitor = DriverMonitor(config)
    st.session_state.last_snapshot_alert_count = 0
    st.session_state.last_snapshot_path = ""
    st.session_state.last_auto_dispatch_alert_count = 0

monitor: DriverMonitor = st.session_state.monitor

if not start_monitoring:
    status_placeholder.markdown(
        """
        <div class="status-strip">
            <div class="status-title">System Standby</div>
            <p class="status-copy">Start live monitoring when the driver camera is ready.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    feed_container.markdown(
        """
        <div class="feed-frame">
            <div class="standby-frame">
                <div>
                    <div class="standby-title">Camera Standby</div>
                    <div class="standby-copy">Choose a source, then start live detection.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    events = read_events(Path(config.event_log_path))
    if not events.empty:
        with events_placeholder.container():
            st.subheader("Recent Event History")
            display_cols = [
                column for column in ["timestamp", "event_type", "severity", "risk_score", "ear", "mar", "head_drop", "details"]
                if column in events.columns
            ]
            st.dataframe(events[display_cols].tail(12), width="stretch", hide_index=True)
    st.stop()

if source_mode in {"Upload demo video", "Video file path", "Remote/IP camera"} and config.resolved_camera_source in ("", None):
    st.error("Choose a valid video or camera source before starting detection.")
    st.stop()

cap = cv2.VideoCapture(config.resolved_camera_source)
if not cap.isOpened():
    st.error(f"Unable to open camera source {config.resolved_camera_source}.")
    st.stop()

try:
    while start_monitoring:
        success, frame = cap.read()
        if not success:
            if loop_video:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            st.warning("The video ended or the camera frame could not be read.")
            break

        analysis = monitor.analyze(frame)
        update_session_metrics(analysis)
        overlay = monitor.draw_overlay(frame, analysis)
        rgb_overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

        if analysis.alert_count > st.session_state.get("last_snapshot_alert_count", 0):
            st.session_state.last_snapshot_path = save_snapshot(overlay, config, analysis.status)
            st.session_state.last_snapshot_alert_count = analysis.alert_count

        if (
            analysis.alert_count > st.session_state.get("last_auto_dispatch_alert_count", 0)
            and analysis.severity in {"HIGH", "CRITICAL"}
        ):
            append_dispatch_action(
                config,
                "AUTO_DISPATCH_NOTIFY",
                f"{analysis.status}: {analysis.recommendation}",
                analysis.risk_score,
            )
            st.session_state.last_auto_dispatch_alert_count = analysis.alert_count

        status_placeholder.markdown(
            f"""
            <div class="status-strip {severity_class(analysis.severity)}">
                <div class="status-title">{analysis.status} · {analysis.severity}</div>
                <p class="status-copy">{analysis.recommendation}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_placeholders[0].metric("Risk Score", f"{analysis.risk_score:.0f}/100")
        metric_placeholders[1].metric("Eye Closure", f"{analysis.closed_eye_seconds:.1f}s")
        metric_placeholders[2].metric("EAR", f"{analysis.ear:.3f}")
        metric_placeholders[3].metric("Yawns", analysis.yawn_count)
        metric_placeholders[4].metric("Alerts", analysis.alert_count)

        feed_container.image(rgb_overlay, channels="RGB", width="stretch")

        if analysis.active_signals:
            signals_placeholder.warning("Active fatigue signals: " + ", ".join(analysis.active_signals))
        else:
            signals_placeholder.success("No active fatigue signals.")

        if show_signal_chart:
            chart_rows = pd.DataFrame(st.session_state.chart_rows)
            with chart_placeholder.container():
                st.subheader("Live Signal Trends")
                if chart_rows.empty:
                    st.info("Signal chart will appear after frames are analyzed.")
                else:
                    st.line_chart(chart_rows.set_index("Time"), height=220)
        else:
            chart_placeholder.empty()

        events = read_events(Path(config.event_log_path))
        with live_summary_placeholder.container():
            live_summary = st.session_state.ai_summary_text or local_ai_summary(events, summary_minutes)
            live_source = st.session_state.ai_summary_source if st.session_state.ai_summary_text else "local AI-style fallback"
            st.markdown(summary_box(live_summary, live_source), unsafe_allow_html=True)

        with summary_placeholder.container():
            st.subheader("Session Summary")
            summary = session_summary(analysis, config)
            summary_cols = st.columns(2)
            for index, (label, value) in enumerate(summary.items()):
                summary_cols[index % 2].metric(label, value)

        snapshot_path = st.session_state.get("last_snapshot_path", "")
        with snapshot_placeholder.container():
            st.subheader("Latest Alert Snapshot")
            if snapshot_path:
                st.image(snapshot_path, width="stretch")
                st.caption(Path(snapshot_path).name)
            else:
                st.info("No alert snapshots yet.")

        if not events.empty:
            with events_placeholder.container():
                st.subheader("Recent Event History")
                display_cols = [
                    column for column in ["timestamp", "event_type", "severity", "risk_score", "ear", "mar", "head_drop", "details"]
                    if column in events.columns
                ]
                st.dataframe(events[display_cols].tail(12), width="stretch", hide_index=True)
        time.sleep(1 / config.target_fps)
finally:
    cap.release()
