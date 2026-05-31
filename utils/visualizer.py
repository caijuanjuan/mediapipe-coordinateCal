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
        h_img, w_img = canvas.shape[:2]

        # ── OpenCV pass: skeleton + dots (no text) ────────────────────────────
        for i, (hand, _) in enumerate(zip(hands, gestures)):
            color = HAND_PALETTE[i % len(HAND_PALETTE)]
            self._draw_skeleton(canvas, hand["keypoints"], hand["scores"], color)
            self._draw_keypoints(canvas, hand["keypoints"], hand["scores"])

        # ── Text pass: render each label as a small patch, paste onto canvas ──
        # Only tiny text-sized regions go through Pillow — no full-frame roundtrip.
        for i, (hand, gesture) in enumerate(zip(hands, gestures)):
            kpts = hand["keypoints"]
            handedness = hand.get("handedness", "Unknown")
            color_bgr = HAND_PALETTE[i % len(HAND_PALETTE)]
            side = handedness[0] if handedness not in ("Unknown", "") else "?"
            label = f"{side} | {gesture}"
            wx, wy = int(kpts[0][0]), int(kpts[0][1])
            self._put_text(canvas, label, wx, wy - 24, color_bgr, size=20)

        self._put_text(canvas, f"FPS: {fps:.1f}", 10, 8, (50, 230, 50), size=22)
        model_text = f"Model: {model_name}"
        tw = self._font(22).getlength(model_text)
        self._put_text(canvas, model_text, int(w_img - tw - 16), 8,
                       (50, 200, 255), size=22)

        return canvas

    # ── Private ───────────────────────────────────────────────────────────────

    def _font(self, size: int) -> ImageFont.FreeTypeFont:
        if size not in self._font_cache:
            self._font_cache[size] = _load_font(size)
        return self._font_cache[size]

    def _put_text(self, canvas: np.ndarray, text: str, x: int, y: int,
                  bgr_color: tuple, size: int):
        """Render `text` onto a small black-boxed patch and paste it into the
        BGR `canvas` in place. Only the text-sized region touches Pillow."""
        font = self._font(size)
        h_img, w_img = canvas.shape[:2]
        pad = 4

        # Glyph bbox relative to draw origin (handles ascender/left bearing)
        l, t, r, b = font.getbbox(text)
        tw, th = r - l, b - t

        # Clamp text origin so the whole box stays inside the frame
        x = max(pad, min(x, w_img - tw - pad * 2))
        y = max(pad, min(y, h_img - th - pad * 2))
        box_x, box_y = x - pad, y - pad
        box_w, box_h = tw + 2 * pad, th + 2 * pad

        # Render onto a tiny RGB patch (black background)
        patch = Image.new("RGB", (box_w, box_h), (0, 0, 0))
        rgb = (bgr_color[2], bgr_color[1], bgr_color[0])
        ImageDraw.Draw(patch).text((pad - l, pad - t), text, font=font, fill=rgb)

        # Paste back as BGR (RGB → BGR via channel reverse)
        canvas[box_y:box_y + box_h, box_x:box_x + box_w] = np.asarray(patch)[:, :, ::-1]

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
