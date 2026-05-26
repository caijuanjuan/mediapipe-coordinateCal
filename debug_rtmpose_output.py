"""Debug script to check RTMPose detection on first few frames."""

import cv2
import numpy as np
from models import get_detector

cap = cv2.VideoCapture("cameraHand.mp4")
if not cap.isOpened():
    print("Cannot open cameraHand.mp4")
    exit(1)

detector = get_detector("rtmpose")

print("Checking first 20 frames for hand detections...\n")
print(f"Frame | Hands Count | Details")
print("-" * 80)

for frame_idx in range(20):
    ret, frame = cap.read()
    if not ret:
        break

    hands = detector.detect(frame)
    hands_count = len(hands)

    if hands_count == 0:
        print(f"{frame_idx:5d} | {hands_count:11d} | No hands detected")
    else:
        for i, hand in enumerate(hands):
            handedness = hand.get("handedness", "Unknown")
            keypoints = hand.get("keypoints", np.array([]))
            scores = hand.get("scores", np.array([]))

            # Calculate average keypoint score
            avg_score = scores.mean() if len(scores) > 0 else 0

            print(f"{frame_idx:5d} | {hands_count:11d} | Hand {i+1}: {handedness}, avg_score={avg_score:.3f}")

detector.close()
cap.release()

print("\nIf frames 0-X show 'No hands detected' but your log file shows hands,")
print("there might be a mismatch between the detector and log file.")
