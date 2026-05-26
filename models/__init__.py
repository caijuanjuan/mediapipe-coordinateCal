from .base_detector import HandDetector
from .mediapipe_detector import MediaPipeHandDetector
from .rtmpose_detector import RTMPoseHandDetector


def get_detector(model_type: str) -> HandDetector:
    """
    Factory function.

    Args:
        model_type: 'mediapipe' or 'rtmpose'
    """
    t = model_type.strip().lower()
    if t == "mediapipe":
        return MediaPipeHandDetector()
    if t == "rtmpose":
        return RTMPoseHandDetector()
    raise ValueError(
        f"Unknown model_type={model_type!r}. Valid choices: 'mediapipe', 'rtmpose'"
    )
