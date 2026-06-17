import cv2
import math
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------------------------------
# MOUTH LANDMARKS
# ---------------------------------

UPPER_LIP = 13
LOWER_LIP = 14

LEFT_MOUTH = 78
RIGHT_MOUTH = 308

# ---------------------------------
# HELPERS
# ---------------------------------

def distance(p1, p2, width, height):

    x1 = int(p1.x * width)
    y1 = int(p1.y * height)

    x2 = int(p2.x * width)
    y2 = int(p2.y * height)

    return math.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )

# ---------------------------------
# MEDIAPIPE
# ---------------------------------

base_options = python.BaseOptions(
    model_asset_path="models/face_landmarker.task"
)

options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1,
    running_mode=vision.RunningMode.VIDEO
)

landmarker = vision.FaceLandmarker.create_from_options(
    options
)

# ---------------------------------
# CAMERA
# ---------------------------------

cap = cv2.VideoCapture(0)

timestamp = 0
yawn_frames = 0
yawn_count = 0
yawn_active = False

while True:

    success, frame = cap.read()

    if not success:
        break

    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    result = landmarker.detect_for_video(
        mp_image,
        timestamp
    )

    timestamp += 33

    mar = 0

    status = "NORMAL"

    if result.face_landmarks:

        landmarks = result.face_landmarks[0]

        vertical = distance(
            landmarks[UPPER_LIP],
            landmarks[LOWER_LIP],
            width,
            height
        )

        horizontal = distance(
            landmarks[LEFT_MOUTH],
            landmarks[RIGHT_MOUTH],
            width,
            height
        )

        mar = vertical / horizontal

        if mar > 0.45:

            yawn_frames += 1

        else:

            yawn_frames = 0

        if yawn_frames > 30:

            status = "YAWNING"

            if not yawn_active:

                yawn_count += 1
                yawn_active = True

        else:

            status = "NORMAL"

            if mar < 0.30:

                yawn_active = False

    cv2.putText(
        frame,
        f"MAR: {mar:.3f}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Status: {status}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Yawns: {yawn_count}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow(
        "Yawning Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()