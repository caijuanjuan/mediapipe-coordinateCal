import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from .base_detector import HandDetector

# Official float16 hand-landmarker model (~5 MB)
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
_MODEL_PATH = Path(__file__).resolve().parent.parent / "hand_landmarker.task"


def _ensure_model() -> str:
    if not _MODEL_PATH.exists():
        print(f"[MediaPipe] Downloading model → {_MODEL_PATH}")
        print("[MediaPipe] (~5 MB, one-time download)")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
        print("[MediaPipe] Download complete.")
    return str(_MODEL_PATH)


class MediaPipeHandDetector(HandDetector):
    """
    Hand keypoint detector using the MediaPipe Tasks API (0.10.14+).
    Runs in VIDEO mode for temporal tracking; falls back gracefully.
    """

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ):
        model_path = _ensure_model()

        base_opts = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        print("[MediaPipe] Initialized (Tasks API) — running on CPU")

    # Resize input to this width before inference; None = no resize.
    # MediaPipe's palm detector runs at 192×192 internally, so anything above
    # ~384px wide gives the same detection quality with less preprocessing cost.
    INFERENCE_WIDTH = 640

    def detect(self, frame: np.ndarray) -> list:
        h, w = frame.shape[:2]

        if self.INFERENCE_WIDTH and w > self.INFERENCE_WIDTH:
            scale = self.INFERENCE_WIDTH / w
            small = cv2.resize(frame, (self.INFERENCE_WIDTH, int(h * scale)),
                               interpolation=cv2.INTER_LINEAR)
        else:
            small = frame

        rgb = np.ascontiguousarray(small[:, :, ::-1])
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires strictly monotonically increasing timestamps (ms)
        timestamp_ms = int((time.monotonic() - self._t0) * 1000)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        hands = []
        if not result.hand_landmarks:
            return hands

        for i, landmarks in enumerate(result.hand_landmarks):
            keypoints = np.array(
                [[lm.x * w, lm.y * h] for lm in landmarks],
                dtype=np.float32,
            )
            scores = np.ones(21, dtype=np.float32)
            handedness = "Unknown"
            if result.handedness and i < len(result.handedness):
                handedness = result.handedness[i][0].category_name
            hands.append(
                {"keypoints": keypoints, "scores": scores, "handedness": handedness}
            )
        return hands

    def close(self):
        self._landmarker.close()

    @property
    def name(self) -> str:
        return "MediaPipe Hands"
