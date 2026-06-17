import streamlit as st
import plotly.graph_objects as go
import pandas as pd

st.set_page_config(
    page_title="Driver Drowsiness Monitoring System",
    page_icon="🚛",
    layout="wide"
)

# ---------- SIDEBAR ----------

with st.sidebar:
    st.title("🚛 Fleet Monitor")

    st.markdown("---")

    st.write("Driver ID")
    st.info("Driver_001")

    st.write("Vehicle")
    st.info("Truck_12")

    st.write("Shift Duration")
    st.info("3h 42m")

# ---------- HEADER ----------

st.title("🚛 Driver Drowsiness Monitoring System")

# ---------- STATUS ----------

st.subheader("Driver Status")

st.success("🟢 AWAKE")

# ---------- METRICS ----------

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("👁 EAR", "0.28")

with col2:
    st.metric("⚠ Alerts", "2")

with col3:
    st.metric("📊 Risk Score", "35")

with col4:
    st.metric("🚦 Risk Level", "LOW")

# ---------- RISK GAUGE ----------

st.subheader("Risk Score")

fig = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=35,
        title={"text": "Current Risk"},
        gauge={
            "axis": {"range": [0, 100]},
            "steps": [
                {"range": [0, 25], "color": "green"},
                {"range": [25, 50], "color": "yellow"},
                {"range": [50, 75], "color": "orange"},
                {"range": [75, 100], "color": "red"},
            ],
        },
    )
)

st.plotly_chart(fig, use_container_width=True)

# ---------- RECOMMENDATION ----------

st.subheader("Recommendation")

st.warning("Take a short break if additional alerts occur.")

# ---------- EVENT HISTORY ----------

st.subheader("Recent Events")

events = pd.DataFrame(
    {
        "Time": ["10:42", "10:48", "11:05"],
        "Event": [
            "Drowsiness Alert",
            "Recovery",
            "Eyes Closed"
        ],
        "Severity": [
            "High",
            "Low",
            "Medium"
        ]
    }
)

st.dataframe(events, use_container_width=True)