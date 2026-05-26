"""
Hand Keypoint Detection — main entry point.

Configuration lives in the block below; no CLI args needed.
"""

import sys
import time
from collections import deque
from pathlib import Path

import cv2


class GestureSequenceAnalyzer:
    """Analyzes gesture sequences to detect screw-turning motions."""

    def __init__(self, window_size: int = 5):
        self.gesture_history: deque = deque(maxlen=window_size)
        self.motion_type = "Unknown"

    def update(self, gesture: str) -> str:
        """
        Update with new gesture and return motion type.

        Returns: "拧螺丝" if Open-Pinch alternating pattern detected, else gesture as-is
        """
        # Extract base gesture (remove any markers)
        base_gesture = gesture.split(" (")[0] if " (" in gesture else gesture
        self.gesture_history.append(base_gesture)

        # Check for Open-Pinch alternating pattern (at least 3 transitions)
        if len(self.gesture_history) >= 3:
            self.motion_type = self._detect_screw_turning()
            if self.motion_type == "拧螺丝":
                return gesture + " (拧螺丝)"

        return gesture

    def _detect_screw_turning(self) -> str:
        """Detect alternating Open-Pinch pattern: Open↔Pinch↔Open↔Pinch..."""
        gestures = list(self.gesture_history)

        # Count transitions between Open and Pinch
        open_pinch_count = 0
        for i in range(len(gestures) - 1):
            curr = "Open" in gestures[i]
            next_ = "Open" in gestures[i + 1]
            # Transition: Open→Pinch or Pinch→Open
            if curr != next_:
                open_pinch_count += 1

        # If we see 5+ alternations in 60 frames, it's likely screw-turning
        if open_pinch_count >= 5:
            return "拧螺丝"

        return "Unknown"


# ════════════════════════════════════════════════════════
#  USER CONFIGURATION — edit these variables
# ════════════════════════════════════════════════════════

MODEL_TYPE = "mediapipe"  # Model backend: 'mediapipe'  or  'rtmpose'
INPUT_SOURCE = "hand10.mp4"  # Input:  path to a video file, or 0 / 1 / ... for a webcam index
OUTPUT_PATH = "hand10-mediapipe-1.mp4"  # Output: path to save the result video, or None to skip saving
gesture_log_file = "hand10-mediapipe-1.txt"  # Output: path to save the gesture log, or None to skip saving
SHOW_PREVIEW = False  # Show a live preview window (press Q to quit early)

# ════════════════════════════════════════════════════════


def main():
    from models import get_detector
    from gesture import GestureRecognizer
    from utils import Visualizer

    # ── Init ─────────────────────────────────────────────────────────────────
    detector = get_detector(MODEL_TYPE)
    recognizer = GestureRecognizer()
    visualizer = Visualizer()
    sequence_analyzer = GestureSequenceAnalyzer(window_size=60)

    # ── Open source ──────────────────────────────────────────────────────────
    src = INPUT_SOURCE if isinstance(INPUT_SOURCE, int) else str(INPUT_SOURCE)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[Error] Cannot open: {INPUT_SOURCE!r}")
        return

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(
        f"[Info] Source: {INPUT_SOURCE}  |  {width}×{height}  |  "
        f"{src_fps:.1f} fps  |  {total if total > 0 else '?'} frames"
    )

    # ── Video writer ─────────────────────────────────────────────────────────
    writer = None
    if OUTPUT_PATH:
        out_path = Path(OUTPUT_PATH)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, src_fps, (width, height))
        print(f"[Info] Output: {out_path.resolve()}")

    # ── Gesture log file ──────────────────────────────────────────────────────
    gesture_log = open(gesture_log_file, "w", encoding="utf-8")
    gesture_log.write(f"Frame | Hands Count | Handedness | Gesture\n")
    gesture_log.write("-" * 60 + "\n")

    # ── Processing loop ───────────────────────────────────────────────────────
    # Rolling window FPS: average over the last 30 frame processing times
    frame_times: deque = deque(maxlen=30)
    # Per-step timings (accumulated over 100 frames for averaging)
    step_times = {
        "read": deque(maxlen=100),
        "detect": deque(maxlen=100),
        "gesture": deque(maxlen=100),
        "visualize": deque(maxlen=100),
        "write": deque(maxlen=100),
        "preview": deque(maxlen=100),
    }
    frame_idx = 0
    print(f"[Info] Running {detector.name}  |  Press Q to stop")

    while True:
        frame_t0 = time.perf_counter()

        # Read frame
        t = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        step_times["read"].append(time.perf_counter() - t)

        # Inference
        t = time.perf_counter()
        hands = detector.detect(frame)
        step_times["detect"].append(time.perf_counter() - t)

        # Gesture recognition
        t = time.perf_counter()
        gestures = [
            recognizer.recognize(h["keypoints"], h.get("handedness", "Unknown"))
            for h in hands
        ]
        step_times["gesture"].append(time.perf_counter() - t)

        # Apply gesture sequence analysis (for screw-turning detection)
        # Analyze the first hand (or primary hand)
        if gestures:
            gestures[0] = sequence_analyzer.update(gestures[0])

        # Log gestures to file (one line per frame)
        hands_count = len(hands)
        if hands and gestures:
            entries = [
                f"{hand.get('handedness', 'Unknown')}:{gesture}"
                for hand, gesture in zip(hands, gestures)
            ]
            gesture_log.write(f"{frame_idx:5d} | {hands_count:11d} | {'; '.join(entries)}\n")
        else:
            gesture_log.write(f"{frame_idx:5d} | {hands_count:11d} | No hands\n")
        gesture_log.flush()

        # Visualisation
        t = time.perf_counter()
        # Replace "Unknown" with empty string for display
        display_gestures = ["" if g == "Unknown" else g for g in gestures]
        result = visualizer.draw(frame, hands, display_gestures, 0, detector.name)
        step_times["visualize"].append(time.perf_counter() - t)

        # Write output
        t = time.perf_counter()
        if writer:
            writer.write(result)
        step_times["write"].append(time.perf_counter() - t)

        # Preview
        t = time.perf_counter()
        if SHOW_PREVIEW:
            cv2.imshow("Hand Keypoint Detection", result)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[Info] Interrupted by user")
                break
        step_times["preview"].append(time.perf_counter() - t)

        frame_time = time.perf_counter() - frame_t0
        frame_times.append(frame_time)
        fps = len(frame_times) / sum(frame_times) if frame_times else 0.0

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"\n  … frame {frame_idx}  |  FPS {fps:.1f}")
            print("  Step times (ms):")
            for step, times in step_times.items():
                if times:
                    avg_ms = (sum(times) / len(times)) * 1000
                    print(f"    {step:12s}: {avg_ms:7.2f}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    gesture_log.close()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    detector.close()

    avg_fps = len(frame_times) / sum(frame_times) if frame_times else 0.0
    print(f"\n[Done] {frame_idx} frames  |  avg FPS: {avg_fps:.1f}")
    if OUTPUT_PATH:
        print(f"[Done] Saved → {Path(OUTPUT_PATH).resolve()}")
    print(f"[Done] Gesture log → {Path('output.txt').resolve()}")


if __name__ == "__main__":
    main()
