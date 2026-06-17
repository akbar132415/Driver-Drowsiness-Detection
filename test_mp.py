import mediapipe as mp

print("MediaPipe Version:", mp.__version__)

try:
    from mediapipe.tasks.python import vision
    print("Tasks API available")
except Exception as e:
    print("Tasks API Error:", e)