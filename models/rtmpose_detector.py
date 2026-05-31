import os
import numpy as np

from .base_detector import HandDetector


def _inject_torch_cuda_path():
    try:
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib) and torch_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
    except ImportError:
        pass


_GPU_ALIASES = {"gpu", "cuda"}


def _select_device(prefer: str = "auto") -> str:
    """Resolve the ONNXRuntime device.

    prefer: 'cpu' forces CPU; 'gpu'/'cuda'/'auto' try CUDA, falling back to CPU
    when onnxruntime-gpu / CUDAExecutionProvider is unavailable.
    """
    if prefer.strip().lower() == "cpu":
        return "cpu"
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


def _kpts_to_box(kpts: np.ndarray) -> tuple:
    """(x1, y1, x2, y2) bounding box from keypoints array."""
    return float(kpts[:, 0].min()), float(kpts[:, 1].min()), \
           float(kpts[:, 0].max()), float(kpts[:, 1].max())


def _iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _nms(hands: list, iou_thresh: float = 0.4) -> list:
    """Suppress duplicate detections that overlap the same hand."""
    if len(hands) <= 1:
        return hands
    ordered = sorted(hands, key=lambda h: h["scores"].mean(), reverse=True)
    keep = []
    for cand in ordered:
        box = _kpts_to_box(cand["keypoints"])
        if all(_iou(box, _kpts_to_box(k["keypoints"])) < iou_thresh for k in keep):
            keep.append(cand)
    return keep


class _Track:
    __slots__ = ("keypoints", "scores", "handedness", "age")

    def __init__(self, hand: dict):
        self.keypoints: np.ndarray = hand["keypoints"]
        self.scores: np.ndarray = hand["scores"]
        self.handedness: str = hand["handedness"]
        self.age: int = 0


class _Tracker:
    """IoU-based multi-hand tracker; coasts lost tracks for up to MAX_AGE frames."""

    MATCH_IOU = 0.25  # minimum IoU to associate a detection with an existing track
    MAX_AGE = 3       # frames a track survives without a matching detection

    def __init__(self):
        self._tracks: list = []

    def update(self, detections: list) -> list:
        n = len(self._tracks)           # tracks carried over from previous frame
        matched_track_ids: set = set()
        matched_det_ids: set = set()

        # Greedy match: each detection → best available track by IoU
        for di, det in enumerate(detections):
            det_box = _kpts_to_box(det["keypoints"])
            best_iou, best_ti = self.MATCH_IOU, -1
            for ti in range(n):
                if ti in matched_track_ids:
                    continue
                iou = _iou(det_box, _kpts_to_box(self._tracks[ti].keypoints))
                if iou > best_iou:
                    best_iou, best_ti = iou, ti

            if best_ti >= 0:
                trk = self._tracks[best_ti]
                trk.keypoints = det["keypoints"]
                trk.scores = det["scores"]
                trk.age = 0
                matched_track_ids.add(best_ti)
                matched_det_ids.add(di)

        # Spawn new tracks for unmatched detections
        for di, det in enumerate(detections):
            if di not in matched_det_ids:
                self._tracks.append(_Track(det))

        # Age existing tracks; keep survivors + all newly spawned tracks
        live: list = []
        for ti in range(n):
            trk = self._tracks[ti]
            if ti not in matched_track_ids:
                trk.age += 1
            if trk.age <= self.MAX_AGE:
                live.append(trk)
        live.extend(self._tracks[n:])   # newly spawned tracks always survive
        self._tracks = live

        return [
            {"keypoints": t.keypoints, "scores": t.scores, "handedness": t.handedness}
            for t in self._tracks
        ]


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

    # Lowered from 0.5 → 0.3 to catch fists and partially occluded hands
    MIN_CONFIDENCE = 0.3

    def __init__(self, device: str = "auto"):
        try:
            from rtmlib import Hand as RTMHand
        except ImportError as e:
            raise ImportError(
                "rtmlib is not installed. Run: pip install rtmlib\n"
                "Then install onnxruntime or onnxruntime-gpu."
            ) from e

        self._device = _select_device(device)
        self._hand = RTMHand(
            backend="onnxruntime",
            device=self._device,
        )
        self._tracker = _Tracker()
        print(f"[RTMPose] Initialized on {self._device.upper()}")
        print(f"[RTMPose] Confidence threshold: {self.MIN_CONFIDENCE}")
        print("[RTMPose] Note: ONNX models will be downloaded on first run if not cached.")

    def detect(self, frame: np.ndarray) -> list:
        result = self._hand(frame)

        if result is None:
            return self._tracker.update([])
        keypoints_batch, scores_batch = result

        if keypoints_batch is None or len(keypoints_batch) == 0:
            return self._tracker.update([])

        hands = []
        for kpts, scores in zip(keypoints_batch, scores_batch):
            scores_arr = np.asarray(scores, dtype=np.float32)
            if scores_arr.mean() < self.MIN_CONFIDENCE:
                continue
            kpts_arr = np.asarray(kpts, dtype=np.float32)
            handedness = self._infer_handedness(kpts_arr)
            hands.append({"keypoints": kpts_arr, "scores": scores_arr, "handedness": handedness})

        hands = _nms(hands)                # remove duplicate detections of the same hand
        return self._tracker.update(hands) # fill short gaps via coasting

    @staticmethod
    def _infer_handedness(kpts: np.ndarray) -> str:
        if len(kpts) < 21:
            return "Unknown"
        wrist = kpts[0, :2]
        thumb_tip = kpts[4, :2]
        pinky_tip = kpts[20, :2]
        wrist_to_thumb = thumb_tip - wrist
        wrist_to_pinky = pinky_tip - wrist
        cross = wrist_to_thumb[0] * wrist_to_pinky[1] - wrist_to_thumb[1] * wrist_to_pinky[0]
        return "Right" if cross > 0 else "Left"

    def close(self):
        pass

    @property
    def name(self) -> str:
        return f"RTMPose ({self._device.upper()})"
