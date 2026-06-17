import cv2
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
DROWSINESS_THRESHOLD = 0.15
DROWSINESS_FRAMES = 90

def distance(p1, p2, width, height):
    x1, y1 = int(p1.x * width), int(p1.y * height)
    x2, y2 = int(p2.x * width), int(p2.y * height)
    return math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

def eye_aspect_ratio(landmarks, eye_points, width, height):
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_points]

    vertical_1 = distance(p2, p6, width, height)
    vertical_2 = distance(p3, p5, width, height)
    horizontal = distance(p1, p4, width, height)

    return (vertical_1 + vertical_2) / (2.0 * horizontal)

base_options = python.BaseOptions(model_asset_path="models/face_landmarker.task")

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    running_mode=vision.RunningMode.VIDEO
)

landmarker = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
timestamp = 0

closed_frames = 0
recovery_frames = 0
alert_active = False
alert_count = 0

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    height, width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = landmarker.detect_for_video(mp_image, timestamp)
    timestamp += 33

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, width, height)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, width, height)
        avg_ear = (left_ear + right_ear) / 2

        if avg_ear < DROWSINESS_THRESHOLD:
            closed_frames += 1
        else:
            closed_frames = 0

        seconds_closed = closed_frames / 30

        if closed_frames > DROWSINESS_FRAMES:

            status = "DROWSINESS ALERT"

            if not alert_active:
                alert_count += 1

            alert_active = True
            recovery_frames = 0

        elif alert_active:

            recovery_frames += 1

            if recovery_frames < 90:
                status = "RECOVERING"
            else:
                alert_active = False
                status = "AWAKE"

        elif avg_ear < DROWSINESS_THRESHOLD:

            status = "EYES CLOSED"

        else:

            status = "AWAKE"

        cv2.putText(
            frame,
            f"EAR: {avg_ear:.3f}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Status: {status}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"Closed: {seconds_closed:.1f}s",
            (20,120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

        cv2.putText(
            frame,
            f"Frames: {closed_frames}",
            (20,160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255,0,0),
            2
        )

        cv2.putText(
            frame,
            f"Alerts: {alert_count}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )
    cv2.imshow("Live EAR Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()