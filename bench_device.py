"""Benchmark MediaPipe detect() on CPU vs GPU over the same frames."""
import time
import cv2
import numpy as np
from models import get_detector

VIDEO = "video/hand.mp4"
MAX_FRAMES = 300       # cap so the run is quick
WARMUP = 5             # ignore first few frames (lazy init / first GPU upload)


def load_frames(path, n):
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < n:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(f)
    cap.release()
    return frames


def bench(device, frames):
    det = get_detector("mediapipe", device)
    times = []
    for i, f in enumerate(frames):
        t = time.perf_counter()
        det.detect(f)
        dt = time.perf_counter() - t
        if i >= WARMUP:
            times.append(dt)
    det.close()
    arr = np.array(times) * 1000  # ms
    return arr


def main():
    frames = load_frames(VIDEO, MAX_FRAMES)
    print(f"Loaded {len(frames)} frames from {VIDEO}\n")

    results = {}
    for device in ("cpu", "gpu"):
        arr = bench(device, frames)
        results[device] = arr
        print(
            f"[{device.upper():3s}] detect/frame  "
            f"mean={arr.mean():6.2f} ms  median={np.median(arr):6.2f} ms  "
            f"p90={np.percentile(arr,90):6.2f} ms  "
            f"-> {1000/arr.mean():5.1f} detect-fps"
        )

    cpu, gpu = results["cpu"].mean(), results["gpu"].mean()
    faster = "GPU" if gpu < cpu else "CPU"
    print(f"\n{faster} is faster: {max(cpu,gpu)/min(cpu,gpu):.2f}x "
          f"(CPU {cpu:.2f} ms vs GPU {gpu:.2f} ms)")


if __name__ == "__main__":
    main()
