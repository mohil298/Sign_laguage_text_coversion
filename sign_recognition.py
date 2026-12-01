"""Shared MediaPipe preprocessing and model prediction for Streamlit."""

from __future__ import annotations

import io
import pickle
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image


LABELS = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H",
    8: "I", 9: "J", 10: "K", 11: "L", 12: "M", 13: "N", 14: "O",
    15: "P", 16: "Q", 17: "R", 18: "S", 19: "T", 20: "U", 21: "V",
    22: "W", 23: "X", 24: "Y", 25: "Z", 26: "Hello", 27: "Done",
    28: "Thank You", 29: "I Love you", 30: "Sorry", 31: "Please",
    32: "You are welcome.",
}

FINGER_COLORS = {
    "thumb": (255, 110, 35),
    "index": (40, 210, 55),
    "middle": (20, 220, 255),
    "ring": (175, 75, 170),
    "pinky": (20, 155, 255),
}
FINGER_POINTS = {
    "thumb": {1, 2, 3, 4},
    "index": {5, 6, 7, 8},
    "middle": {9, 10, 11, 12},
    "ring": {13, 14, 15, 16},
    "pinky": {17, 18, 19, 20},
}


def draw_prediction_overlay(frame: np.ndarray, prediction: dict | None) -> np.ndarray:
    """Draw a dark hand box, colored landmark skeleton, and label over a BGR frame."""
    if not prediction:
        return frame

    height, width = frame.shape[:2]
    points = prediction["landmarks"]
    pixels = [(int(x * width), int(y * height)) for x, y in points]
    left = max(0, min(x for x, _ in pixels))
    top = max(0, min(y for _, y in pixels))
    right = min(width - 1, max(x for x, _ in pixels))
    bottom = min(height - 1, max(y for _, y in pixels))

    for start, end in mp.solutions.hands.HAND_CONNECTIONS:
        color = next(
            (FINGER_COLORS[name] for name, joints in FINGER_POINTS.items() if start in joints and end in joints),
            (165, 165, 165),
        )
        cv2.line(frame, pixels[start], pixels[end], color, max(2, width // 270), cv2.LINE_AA)

    for index, point in enumerate(pixels):
        color = next(
            (FINGER_COLORS[name] for name, joints in FINGER_POINTS.items() if index in joints),
            (230, 230, 230),
        )
        cv2.circle(frame, point, max(4, width // 150), color, -1, cv2.LINE_AA)

    cv2.rectangle(frame, (left - 10, top - 10), (right + 10, bottom + 10), (0, 0, 0), 4)
    label = str(prediction["label"])
    label_y = max(34, top - 20)
    cv2.putText(frame, label, (left - 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (245, 245, 245), 6, cv2.LINE_AA)
    cv2.putText(frame, label, (left - 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3, cv2.LINE_AA)
    return frame


class SignRecognitionError(Exception):
    """A message suitable for showing in the app when recognition fails."""


class SignRecognizer:
    def __init__(self, model_path: str | Path = "model.p") -> None:
        path = Path(model_path)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        if not path.exists():
            raise SignRecognitionError(f"Could not find the trained model at {path}.")
        try:
            with path.open("rb") as model_file:
                self.model = pickle.load(model_file)["model"]
        except Exception as exc:
            raise SignRecognitionError(f"Could not load the trained model: {exc}") from exc
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.3,
        )
        self.drawer = mp.solutions.drawing_utils

    def process_frame(
        self, frame: np.ndarray, *, draw: bool = True
    ) -> tuple[dict[str, object] | None, np.ndarray]:
        """Predict from one BGR frame and return it with the hand overlay."""
        results = self.hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not results.multi_hand_landmarks:
            return None, frame.copy()

        landmarks = results.multi_hand_landmarks[0]
        xs = [point.x for point in landmarks.landmark]
        ys = [point.y for point in landmarks.landmark]
        min_x, min_y = min(xs), min(ys)
        features = np.asarray(
            [value for x, y in zip(xs, ys) for value in (x - min_x, y - min_y)],
            dtype=np.float32,
        )
        try:
            probabilities = self.model.predict_proba([features])[0]
            winner = int(np.argmax(probabilities))
            class_id = int(self.model.classes_[winner])
            label = LABELS[class_id]
            alternatives = [
                {
                    "label": LABELS[int(self.model.classes_[index])],
                    "confidence": float(probabilities[index]),
                }
                for index in np.argsort(probabilities)[::-1][:3]
            ]
        except (ValueError, KeyError, IndexError, AttributeError) as exc:
            raise SignRecognitionError(
                "The model output did not match the project's 33 sign labels."
            ) from exc

        prediction = {
            "label": label,
            "confidence": float(probabilities[winner]),
            "landmarks": [(float(x), float(y)) for x, y in zip(xs, ys)],
            "alternatives": alternatives,
        }
        if draw:
            return prediction, draw_prediction_overlay(frame.copy(), prediction)
        return prediction, frame

    def predict(self, image_bytes: bytes) -> dict[str, object]:
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as exc:
            raise SignRecognitionError("That image could not be opened. Try a JPG or PNG image.") from exc
        frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        prediction, annotated = self.process_frame(frame)
        if prediction is None:
            raise SignRecognitionError(
                "No hand was detected. Try a brighter image with your full hand visible."
            )
        prediction["preview"] = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return prediction
