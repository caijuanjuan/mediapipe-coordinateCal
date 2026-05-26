"""Debug script to inspect rtmlib Hand output structure."""

import cv2
import numpy as np

cap = cv2.VideoCapture("input.mp4")
if not cap.isOpened():
    print("Cannot open input.mp4")
    exit(1)

ret, frame = cap.read()
if not ret:
    print("Cannot read frame")
    exit(1)

try:
    from rtmlib import Hand
    hand = Hand(backend="onnxruntime")
    result = hand(frame)

    print("=" * 60)
    print("Full result structure:")
    print(f"Type: {type(result)}")
    print(f"Result: {result}")

    if result is not None:
        print(f"\nResult length: {len(result)}")
        for i, item in enumerate(result):
            print(f"\nItem {i}:")
            print(f"  Type: {type(item)}")
            print(f"  Shape: {getattr(item, 'shape', 'N/A')}")
            if isinstance(item, np.ndarray):
                print(f"  Content shape: {item.shape}")
                print(f"  First element: {item[0] if len(item) > 0 else 'empty'}")
            else:
                print(f"  Content: {item[:3] if hasattr(item, '__getitem__') else item}")

    print("\n" + "=" * 60)
    print("Trying to inspect Hand class attributes:")
    print(dir(hand))

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

cap.release()
