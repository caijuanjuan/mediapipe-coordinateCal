"""
Three-gesture hand recognizer: 握拳 Fist · 抓握 Grasp · 抓握+转动 Rotation

Screwing (转动) detection uses a dual criterion:
  1. Wrist stable in world frame  — rules out whole-hand translation/rotation
  2. Fingertips rotating in palm's local coordinate frame — finger-driven motion

The local frame is built with WRIST as origin and WRIST→MIDDLE_MCP as the
forward axis, normalized by palm size.  Any rigid-body motion of the whole hand
leaves local-frame coordinates unchanged; only finger movement relative to the
palm changes them.
"""

from collections import deque
import numpy as np

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP,  INDEX_PIP,  INDEX_DIP,  INDEX_TIP  = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP,   RING_PIP,   RING_DIP,   RING_TIP   = 13, 14, 15, 16
PINKY_MCP,  PINKY_PIP,  PINKY_DIP,  PINKY_TIP  = 17, 18, 19, 20

# (tip, mcp) pairs for curl-ratio computation
_FINGERS = (
    (INDEX_TIP,  INDEX_MCP),
    (MIDDLE_TIP, MIDDLE_MCP),
    (RING_TIP,   RING_MCP),
    (PINKY_TIP,  PINKY_MCP),
)

# Tips tracked for rotation — thumb most visible during screwing, index/middle confirm
_ROT_TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP)


class GestureRecognizer:
    """
    Stateful three-class gesture recognizer.
    Create one instance per tracked hand to keep histories independent.
    """

    # After screwing is confirmed, hold the label for this many frames so that
    # brief low-velocity moments (direction reversals) don't break continuity.
    _HOLDOVER_FRAMES = 15

    def __init__(self, history_len: int = 20):
        # World-coordinate wrist positions (raw pixels)
        self._wrist_pos_hist:    deque = deque(maxlen=history_len)
        # Palm size (pixels) for normalization
        self._palm_size_hist:    deque = deque(maxlen=history_len)
        # Angular positions (rad) of [THUMB, INDEX, MIDDLE] tips in local frame
        self._local_angles_hist: deque = deque(maxlen=history_len)
        # Frames remaining in screwing holdover
        self._screwing_holdover: int = 0

    # ── Geometry ──────────────────────────────────────────────────────────────

    def _palm_size(self, kpts: np.ndarray) -> float:
        return float(np.linalg.norm(kpts[MIDDLE_MCP] - kpts[WRIST])) + 1e-6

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

    def _to_local(self, kpts: np.ndarray) -> np.ndarray:
        """
        Transform all 21 keypoints into the palm's local coordinate frame.

        Steps:
          1. Translate: subtract WRIST so wrist becomes origin
          2. Rotate:    project onto (forward, side) axes where
                        forward = unit(MIDDLE_MCP - WRIST)
                        side    = perpendicular to forward (left-hand rule)
          3. Scale:     divide by palm size

        After this transform, rigid-body motion of the whole hand (translation,
        rotation, zoom) has no effect.  Only finger motion relative to the palm
        changes the local coordinates.
        """
        wrist = kpts[WRIST]
        fwd   = kpts[MIDDLE_MCP] - wrist
        scale = np.linalg.norm(fwd) + 1e-6
        fwd   = fwd / scale
        side  = np.array([-fwd[1], fwd[0]])          # 90° CCW of forward
        shifted = kpts - wrist
        local = np.column_stack([shifted @ fwd, shifted @ side])
        return local / scale

    def _tip_local_angles(self, local: np.ndarray) -> np.ndarray:
        """Angular position (rad) of each tracked fingertip in the local frame."""
        return np.array([
            np.arctan2(local[tip, 1], local[tip, 0]) for tip in _ROT_TIPS
        ])

    # ── History management ────────────────────────────────────────────────────

    def _update_histories(self, kpts: np.ndarray) -> None:
        palm = self._palm_size(kpts)
        self._wrist_pos_hist.append(kpts[WRIST].copy())
        self._palm_size_hist.append(palm)
        self._local_angles_hist.append(self._tip_local_angles(self._to_local(kpts)))

    # ── Dual screwing criterion ───────────────────────────────────────────────

    def _wrist_stable(self) -> bool:
        """
        Returns True when the wrist hasn't moved much in world coordinates.
        Uses per-frame speed (not total displacement) so slow hand drift during
        screwing doesn't disqualify the detection.
        Threshold: avg frame-to-frame speed < 4 % of palm size.
        """
        if len(self._wrist_pos_hist) < 5:
            return False
        pos  = np.array(list(self._wrist_pos_hist)[-5:])       # (5, 2)
        palm = float(np.mean(list(self._palm_size_hist)[-5:]))
        speeds = np.linalg.norm(np.diff(pos, axis=0), axis=1)  # (4,) px/frame
        return float(np.mean(speeds)) < palm * 0.04

    def _fingers_rotating_locally(self) -> bool:
        """
        Returns True when fingertips are actively rotating relative to the palm.

        Thresholds are tuned for ~1 Hz screwing (±20° amplitude ≈ 2-3 °/frame avg):
          - mean |Δangle| across 3 tips > 2 °/frame
          - at least 2 of the 5 most recent frames each exceed 2 °/frame
        Direction-agnostic — catches both one-way and back-and-forth motion.
        """
        if len(self._local_angles_hist) < 7:
            return False
        angles = np.array(self._local_angles_hist)          # (N, 3)
        diffs  = np.diff(angles, axis=0)                    # (N-1, 3)
        diffs  = ((diffs + np.pi) % (2 * np.pi)) - np.pi   # wrap to [−π, π]
        recent = diffs[-5:]                                  # (5, 3)

        mean_speed   = float(np.mean(np.abs(recent)))
        frame_speeds = np.mean(np.abs(recent), axis=1)      # (5,) per-frame mean across tips
        active       = int(np.sum(frame_speeds > np.radians(2)))
        return mean_speed > np.radians(2) and active >= 2

    def _is_screwing(self) -> bool:
        """Wrist steady in world frame AND fingertips rotating in local frame."""
        return self._wrist_stable() and self._fingers_rotating_locally()

    # ── Public API ────────────────────────────────────────────────────────────

    def recognize(self, kpts: np.ndarray, _handedness: str = "Unknown") -> str:
        """
        Classify gesture.

        Args:
            kpts:        (21, 2) or (21, 3) pixel coordinates
            _handedness: unused, kept for API compatibility

        Returns:
            "握拳 Fist" | "抓握 Grasp" | "抓握 Grasp + 转动 Rotation" | "Unknown"
        """
        if kpts is None or kpts.shape[0] != 21:
            return "Unknown"

        kpts = kpts[:, :2].astype(float)
        self._update_histories(kpts)

        ratios = self._curl_ratios(kpts)
        mean_r = float(np.mean(ratios))
        max_r  = float(np.max(ratios))

        # 握拳: all 4 fingers tightly curled (>3/4 bend)
        if mean_r < 1.1 and max_r < 1.4:
            return "握拳 Fist"

        # 抓握 zone: partial curl (1/3–3/4 bend)
        if mean_r < 2.3 and max_r < 2.8:
            if self._is_screwing():
                self._screwing_holdover = self._HOLDOVER_FRAMES   # confirmed — reset/extend
            if self._screwing_holdover > 0:
                self._screwing_holdover -= 1
                return "抓握 Grasp + 转动 Rotation"
            return "抓握 Grasp"

        return "Unknown"
