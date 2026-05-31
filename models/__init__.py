from .base_detector import HandDetector
from .mediapipe_detector import MediaPipeHandDetector
from .rtmpose_detector import RTMPoseHandDetector


def get_detector(model_type: str, device: str = "cpu") -> HandDetector:
    """
    Factory function.

    Args:
        model_type: 'mediapipe' or 'rtmpose'
        device: 'cpu' or 'gpu' (alias 'cuda'). Both backends fall back to CPU
                if the requested GPU path is unavailable.
    """
    t = model_type.strip().lower()
    if t == "mediapipe":
        return MediaPipeHandDetector(device=device)
    if t == "rtmpose":
        return RTMPoseHandDetector(device=device)
    raise ValueError(
        f"Unknown model_type={model_type!r}. Valid choices: 'mediapipe', 'rtmpose'"
    )
