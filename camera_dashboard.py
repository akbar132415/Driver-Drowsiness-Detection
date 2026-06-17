import streamlit as st
import cv2

st.set_page_config(layout="wide")

st.title("🚛 Driver Monitoring System")

camera_placeholder = st.empty()

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        st.error("Camera Error")
        break

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    camera_placeholder.image(
        frame,
        channels="RGB",
        use_container_width=True
    )