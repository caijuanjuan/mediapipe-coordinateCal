"""
HandSession — a stateful, frame-by-frame hand keypoint + gesture API.

This is the single entry point the C++ side ultimately drives (through the
shared-memory service in shm_server.py). It is deliberately transport-agnostic:
you can also import and call it directly from Python for testing.

It MUST be a long-lived object, not re-created per frame, because both the
detector (MediaPipe runs in VIDEO mode with temporal tracking) and the gesture
recognizer (rotation detection needs a 20-frame history) are stateful.
"""

import time
from collections import deque

import numpy as np

from models import get_detector
from gesture import GestureRecognizer


class HandSession:
    def __init__(self, model_type: str = "mediapipe", device: str = "gpu"):
        self.detector = get_detector(model_type, device)
        # handedness → GestureRecognizer (one history per hand side), matching main.py
        self._recognizers: dict = {}
        # rolling-window inference FPS over the last 30 frames
        self._frame_times: deque = deque(maxlen=30)
        self.fps: float = 0.0

    @property
    def model_name(self) -> str:
        return self.detector.name

    def process(self, frame_bgr: np.ndarray) -> dict:
        """
        Run detection + gesture recognition on one BGR frame.

        Returns a JSON-serializable dict:
            {
              "fps":   float,                  # rolling inference FPS
              "model": str,                    # e.g. "MediaPipe Hands (GPU)"
              "hands": [
                {
                  "handedness": "Left"|"Right"|"Unknown",
                  "gesture":    str,           # display string ("" when Unknown)
                  "keypoints":  [[x, y], ...]  # 21 pairs, original-frame pixels
                  "scores":     [s, ...]       # 21 floats in [0, 1]
                },
                ...
              ]
            }
        """
        t0 = time.perf_counter()

        hands = self.detector.detect(frame_bgr)

        out_hands = []
        for h in hands:
            side = h.get("handedness", "Unknown")
            if side not in self._recognizers:
                self._recognizers[side] = GestureRecognizer()
            gesture = self._recognizers[side].recognize(h["keypoints"], side)
            # Match main.py: "Unknown" is shown as empty string
            display = "" if gesture == "Unknown" else gesture
            out_hands.append({
                "handedness": side,
                "gesture": display,
                "keypoints": np.asarray(h["keypoints"], dtype=float).tolist(),
                "scores": np.asarray(h["scores"], dtype=float).tolist(),
            })

        dt = time.perf_counter() - t0
        self._frame_times.append(dt)
        self.fps = len(self._frame_times) / sum(self._frame_times) if self._frame_times else 0.0

        return {
            "fps": round(self.fps, 2),
            "model": self.detector.name,
            "hands": out_hands,
        }

    def close(self):
        self.detector.close()
