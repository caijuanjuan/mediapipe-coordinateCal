# Hand skeleton connections (landmark index pairs)
HAND_CONNECTIONS = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm cross-links
    (5, 9), (9, 13), (13, 17),
]

# BGR color per landmark: wrist(0) + thumb(1-4) + index(5-8) + middle(9-12) + ring(13-16) + pinky(17-20)
LANDMARK_COLORS = [
    (255, 255, 255),                                                        # 0  wrist
    (80,  80, 255), (60,  60, 235), (40,  40, 215), (20,  20, 195),        # 1-4  thumb  (red)
    (80, 255, 255), (60, 235, 235), (40, 215, 215), (20, 195, 195),        # 5-8  index  (yellow)
    (80, 255,  80), (60, 235,  60), (40, 215,  40), (20, 195,  20),        # 9-12 middle (green)
    (255,  80,  80), (235,  60,  60), (215,  40,  40), (195,  20,  20),    # 13-16 ring  (blue)
    (255,  80, 255), (235,  60, 235), (215,  40, 215), (195,  20, 195),    # 17-20 pinky (magenta)
]

# Per-hand overlay colors (cycling)
HAND_PALETTE = [
    (0, 230, 120),   # green
    (0, 160, 255),   # orange
    (255, 220, 0),   # cyan-yellow
    (220,  50, 255), # purple
]
