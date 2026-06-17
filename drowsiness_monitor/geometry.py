import math
from typing import Sequence


LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 78
RIGHT_MOUTH = 308
NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10


def distance(p1, p2, width: int, height: int) -> float:
    x1, y1 = p1.x * width, p1.y * height
    x2, y2 = p2.x * width, p2.y * height
    return math.hypot(x2 - x1, y2 - y1)


def eye_aspect_ratio(landmarks: Sequence, eye_points: Sequence[int], width: int, height: int) -> float:
    p1, p2, p3, p4, p5, p6 = [landmarks[i] for i in eye_points]
    vertical_1 = distance(p2, p6, width, height)
    vertical_2 = distance(p3, p5, width, height)
    horizontal = max(distance(p1, p4, width, height), 1.0)
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def average_eye_aspect_ratio(landmarks: Sequence, width: int, height: int) -> float:
    left = eye_aspect_ratio(landmarks, LEFT_EYE, width, height)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE, width, height)
    return (left + right) / 2.0


def mouth_aspect_ratio(landmarks: Sequence, width: int, height: int) -> float:
    vertical = distance(landmarks[UPPER_LIP], landmarks[LOWER_LIP], width, height)
    horizontal = max(distance(landmarks[LEFT_MOUTH], landmarks[RIGHT_MOUTH], width, height), 1.0)
    return vertical / horizontal


def head_drop_ratio(landmarks: Sequence) -> float:
    """A lightweight head-nod proxy based on nose position within the face."""
    top_y = landmarks[FOREHEAD].y
    chin_y = landmarks[CHIN].y
    face_height = max(chin_y - top_y, 0.001)
    return (landmarks[NOSE_TIP].y - top_y) / face_height
