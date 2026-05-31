import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import HAND_CONNECTIONS, LANDMARK_COLORS, HAND_PALETTE

# Chinese fonts, tried in order (Windows paths first, then Linux)
_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    # Linux (Noto CJK / Droid fallback)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            continue
    # Pillow built-in fallback (ASCII only, but won't crash)
    return ImageFont.load_default()


class Visualizer:
    """
    Draws hand skeleton and keypoints via OpenCV (fast),
    then renders Chinese/Unicode text via Pillow.
    """

    def __init__(self):
        self._font_cache: dict = {}

    # ── Public ────────────────────────────────────────────────────────────────

    def draw(
        self,
        frame: np.ndarray,
        hands: list,
        gestures: list,
        fps: float,
        model_name: str,
    ) -> np.ndarray:
        canvas = frame.copy()

        # ── OpenCV pass: skeleton + dots (no text) ────────────────────────────
        for i, (hand, _) in enumerate(zip(hands, gestures)):
            color = HAND_PALETTE[i % len(HAND_PALETTE)]
            self._draw_skeleton(canvas, hand["keypoints"], hand["scores"], color)
            self._draw_keypoints(canvas, hand["keypoints"], hand["scores"])

        # ── Pillow pass: all text (supports Chinese) ──────────────────────────
        pil = Image.fromarray(canvas[:, :, ::-1])   # BGR → RGB
        draw = ImageDraw.Draw(pil)
        h_img, w_img = frame.shape[:2]

        for i, (hand, gesture) in enumerate(zip(hands, gestures)):
            kpts = hand["keypoints"]
            handedness = hand.get("handedness", "Unknown")
            color_bgr = HAND_PALETTE[i % len(HAND_PALETTE)]
            side = handedness[0] if handedness not in ("Unknown", "") else "?"
            label = f"{side} | {gesture}"
            wx, wy = int(kpts[0][0]), int(kpts[0][1])
            self._put_text(draw, label, wx, wy - 24, color_bgr, size=20, w=w_img, h=h_img)

        self._put_text(draw, f"FPS: {fps:.1f}", 10, 8,
                       (50, 230, 50), size=22, w=w_img, h=h_img)
        model_text = f"Model: {model_name}"
        font22 = self._font(22)
        tw = draw.textlength(model_text, font=font22)
        self._put_text(draw, model_text, int(w_img - tw - 16), 8,
                       (50, 200, 255), size=22, w=w_img, h=h_img)

        return np.array(pil)[:, :, ::-1]           # RGB → BGR

    # ── Private ───────────────────────────────────────────────────────────────

    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        if size not in self._font_cache:
            self._font_cache[size] = _load_font(size)
        return self._font_cache[size]

    def _put_text(self, draw: ImageDraw.Draw, text: str, x: int, y: int,
                  bgr_color: tuple, size: int, w: int, h: int):
        font = self._font(size)
        rgb = (bgr_color[2], bgr_color[1], bgr_color[0])

        # Measure text
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]

        # Clamp to frame
        pad = 4
        x = max(pad, min(x, w - tw - pad * 2))
        y = max(pad, min(y, h - th - pad * 2))

        # Black background box
        draw.rectangle([x - pad, y - pad, x + tw + pad, y + th + pad], fill=(0, 0, 0))
        draw.text((x, y), text, font=font, fill=rgb)

    def _draw_skeleton(self, canvas, kpts, scores, color):
        for a, b in HAND_CONNECTIONS:
            if scores[a] < 0.3 or scores[b] < 0.3:
                continue
            cv2.line(canvas,
                     (int(kpts[a][0]), int(kpts[a][1])),
                     (int(kpts[b][0]), int(kpts[b][1])),
                     color, 2, cv2.LINE_AA)

    def _draw_keypoints(self, canvas, kpts, scores):
        for j, (x, y) in enumerate(kpts):
            if scores[j] < 0.3:
                continue
            cx, cy = int(x), int(y)
            cv2.circle(canvas, (cx, cy), 5, LANDMARK_COLORS[j], -1, cv2.LINE_AA)
            cv2.circle(canvas, (cx, cy), 5, (0, 0, 0), 1, cv2.LINE_AA)
