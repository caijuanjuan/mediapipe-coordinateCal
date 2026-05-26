import os
import numpy as np

from .base_detector import HandDetector


def _inject_torch_cuda_path():
    """
    onnxruntime-gpu needs CuDNN/cuBLAS DLLs at import time.
    On Windows these are often bundled inside PyTorch's lib folder rather
    than installed system-wide, so we prepend that folder to PATH before
    the first onnxruntime import to avoid DLL-load failures.
    """
    try:
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib) and torch_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


def _select_device() -> str:
    """Return 'cuda' if CUDAExecutionProvider is available in onnxruntime, else 'cpu'."""
    _inject_torch_cuda_path()
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            print("[RTMPose] CUDA available — using GPU")
            return "cuda"
    except (ImportError, Exception) as e:
        print(f"[RTMPose] onnxruntime-gpu check failed ({e})")
    print("[RTMPose] Falling back to CPU")
    return "cpu"


class RTMPoseHandDetector(HandDetector):
    """
    Hand keypoint detector using RTMPose via rtmlib.

    Uses RTMDet-Nano for hand detection and RTMPose-M for 21-keypoint estimation.
    ONNX models are downloaded automatically on first run (~50 MB total).

    Requirements:
        pip install rtmlib
        pip install onnxruntime          # CPU
        pip install onnxruntime-gpu      # CUDA
    """

    # Confidence threshold for filtering low-quality detections
    MIN_CONFIDENCE = 0.5

    def __init__(self):
        try:
            from rtmlib import Hand as RTMHand
        except ImportError as e:
            raise ImportError(
                "rtmlib is not installed. Run: pip install rtmlib\n"
                "Then install onnxruntime or onnxruntime-gpu."
            ) from e

        self._device = _select_device()

        # Initialize Hand detector with default models.
        # Models are resolved / downloaded by rtmlib on first call (~50 MB).
        self._hand = RTMHand(
            backend="onnxruntime",
            device=self._device,
        )
        print(f"[RTMPose] Initialized on {self._device.upper()}")
        print(f"[RTMPose] Confidence threshold: {self.MIN_CONFIDENCE}")
        print("[RTMPose] Note: ONNX models will be downloaded on first run if not cached.")

    def detect(self, frame: np.ndarray) -> list:
        result = self._hand(frame)

        # rtmlib returns (keypoints, scores) or may return None when no hand found
        if result is None:
            return []
        keypoints_batch, scores_batch = result

        if keypoints_batch is None or len(keypoints_batch) == 0:
            return []

        hands = []
        for kpts, scores in zip(keypoints_batch, scores_batch):
            scores_arr = np.asarray(scores, dtype=np.float32)
            avg_confidence = scores_arr.mean()

            # Filter out low-confidence detections
            if avg_confidence < self.MIN_CONFIDENCE:
                continue

            # Infer handedness from keypoint geometry
            # 21 keypoints: [wrist(0), thumb(1-4), index(5-8), middle(9-12), ring(13-16), pinky(17-20)]
            kpts_arr = np.asarray(kpts, dtype=np.float32)
            handedness = self._infer_handedness(kpts_arr)

            hands.append(
                {
                    "keypoints": kpts_arr,
                    "scores": scores_arr,
                    "handedness": handedness,
                }
            )
        return hands

    @staticmethod
    def _infer_handedness(kpts: np.ndarray) -> str:
        """
        Infer left/right hand from keypoint positions.
        Uses thumb and pinky finger positions relative to the palm center.
        kpts: shape (21, 2) or (21, 3), 21 hand keypoints
        Returns: 'Right' or 'Left'
        """
        if len(kpts) < 21:
            return "Unknown"

        # Keypoint indices: 0=wrist, 1-4=thumb, 5-8=index, 17-20=pinky
        wrist = kpts[0, :2]
        thumb_tip = kpts[4, :2]
        pinky_tip = kpts[20, :2]

        # Vector from wrist to thumb vs wrist to pinky
        wrist_to_thumb = thumb_tip - wrist
        wrist_to_pinky = pinky_tip - wrist

        # Cross product sign indicates handedness
        # Positive: right hand, Negative: left hand
        cross = wrist_to_thumb[0] * wrist_to_pinky[1] - wrist_to_thumb[1] * wrist_to_pinky[0]

        return "Right" if cross > 0 else "Left"

    def close(self):
        pass  # rtmlib cleans up automatically

    @property
    def name(self) -> str:
        return f"RTMPose ({self._device.upper()})"
