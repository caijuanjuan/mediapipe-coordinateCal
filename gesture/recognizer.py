"""
Three-gesture hand recognizer: 握拳 Fist · 抓握 Grasp · 转动 Rotation
Input: 21 MediaPipe-format keypoints, (21, 2) or (21, 3) pixel coords.

Decision logic:
  1. Curl ratios → 握拳 (tight) or 抓握 zone (partial)
  2. Inside 抓握 zone: thumb angle in palm frame → if rotating → 转动
"""

from collections import deque
import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP,  INDEX_PIP,  INDEX_DIP,  INDEX_TIP  = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP,   RING_PIP,   RING_DIP,   RING_TIP   = 13, 14, 15, 16
PINKY_MCP,  PINKY_PIP,  PINKY_DIP,  PINKY_TIP  = 17, 18, 19, 20

_FINGERS = (
    (INDEX_TIP,  INDEX_MCP),
    (MIDDLE_TIP, MIDDLE_MCP),
    (RING_TIP,   RING_MCP),
    (PINKY_TIP,  PINKY_MCP),
)


class GestureRecognizer:
    """
    Stateful three-class gesture recognizer.
    One instance per tracked hand.
    """

    def __init__(self, history_len: int = 12):
        self._thumb_angle_hist: deque = deque(maxlen=history_len)

    # ── Geometry ──────────────────────────────────────────────────────────────

    def _curl_ratios(self, kpts: np.ndarray) -> np.ndarray:
        """
        Tip-to-wrist / MCP-to-wrist distance ratio for each of the 4 fingers.

        Typical values:
          < 1.1   — tightly curled   (fist zone, >3/4 bend)
          1.1–2.3 — partial curl     (grasp zone, 1/3–3/4 bend)
          > 2.3   — extended
        """
        wrist = kpts[WRIST]
        return np.array([
            np.linalg.norm(kpts[tip] - wrist) / (np.linalg.norm(kpts[mcp] - wrist) + 1e-6)
            for tip, mcp in _FINGERS
        ])

    def _thumb_palm_angle(self, kpts: np.ndarray) -> float:
        """
        Angle of the thumb tip in the palm's own coordinate frame
        (forward = wrist→middle-MCP, side = perpendicular).

        This is invariant to whole-hand translation and rotation — it only
        changes when the thumb moves *relative to the palm*, which is the
        primary signal for finger-driven screwing motion.
        """
        wrist = kpts[WRIST]
        fwd = kpts[MIDDLE_MCP] - wrist
        fwd = fwd / (np.linalg.norm(fwd) + 1e-6)
        side = np.array([-fwd[1], fwd[0]])
        thumb_vec = kpts[THUMB_TIP] - wrist
        return float(np.degrees(np.arctan2(
            float(np.dot(thumb_vec, side)),
            float(np.dot(thumb_vec, fwd))
        )))

    # ── Rotation detection ────────────────────────────────────────────────────

    def _is_finger_rotating(self, angle: float) -> bool:
        """
        Direction-agnostic: catches both one-way and back-and-forth screwing.
        Requires avg |Δangle| > 5°/frame AND ≥4 of 5 recent frames actively
        moving (rejects single-frame jumps from hand repositioning).
        """
        self._thumb_angle_hist.append(angle)
        if len(self._thumb_angle_hist) < 6:
            return False
        arr = np.array(self._thumb_angle_hist)
        diffs = ((np.diff(arr) + 180.0) % 360.0) - 180.0
        recent = diffs[-5:]
        return (float(np.mean(np.abs(recent))) > 5.0 and
                int(np.sum(np.abs(recent) > 3.0)) >= 4)

    # ── Public API ────────────────────────────────────────────────────────────

    def recognize(self, kpts: np.ndarray, _handedness: str = "Unknown") -> str:
        """
        Args:
            kpts:        (21, 2) or (21, 3) pixel coordinates
            _handedness: unused, kept for API compatibility

        Returns:
            "握拳 Fist" | "抓握 Grasp" | "抓握 Grasp + 转动 Rotation" | "Unknown"
        """
        if kpts is None or kpts.shape[0] != 21:
            return "Unknown"

        kpts = kpts[:, :2].astype(float)

        # Always update rotation history so timing stays accurate
        is_rotating = self._is_finger_rotating(self._thumb_palm_angle(kpts))

        ratios = self._curl_ratios(kpts)
        mean_r = float(np.mean(ratios))
        max_r  = float(np.max(ratios))

        # 握拳: all 4 fingers tightly curled (>3/4 curl) — rotation not expected here
        if mean_r < 1.1 and max_r < 1.4:
            return "握拳 Fist"

        # 抓握 zone: partial curl (1/3–3/4 bend)
        # lower bound implicit (anything above 握拳); max_r generous for finger variation
        if mean_r < 2.3 and max_r < 2.8:
            if is_rotating:
                return "抓握 Grasp + 转动 Rotation"
            return "抓握 Grasp"

        return "Unknown"
