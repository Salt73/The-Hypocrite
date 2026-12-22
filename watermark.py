"""Dual-layer safety watermarking for The Hypocrite (Visible Logo + Invisible Signature).

Every generated image or video receives:
1. Visible dual-mask crest + 'THE HYPOCRITE · AI' badge in the bottom-right corner.
2. Invisible steganographic LSB signature (`HYPOCRITE_AI_V1|<iso_time>|<hash>`) on images
   plus embedded container metadata on MP4/PNG files so Unmask can verify provenance.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MAGIC_PREFIX = b"HYPOCRITE_AI_V1|"
ASSETS_DIR = Path(__file__).resolve().parent / "static"


def _load_logo_rgba(target_h: int) -> Optional[Image.Image]:
    for name in ("logo.png", "masks.png", "masks.jpg"):
        p = ASSETS_DIR / name
        if p.exists():
            im = Image.open(p).convert("RGBA")
            ratio = target_h / max(im.height, 1)
            new_w = max(12, int(round(im.width * ratio)))
            return im.resize((new_w, target_h), Image.Resampling.LANCZOS)
    return None


def stamp_visible_watermark_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """Overlay The Hypocrite dual-mask badge onto a BGR image/frame."""
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")

    scale = max(0.75, min(1.8, min(w, h) / 720.0))
    pad_x = int(12 * scale)
    pad_y = int(6 * scale)
    logo_h = int(24 * scale)
    font_size = max(11, int(13 * scale))

    try:
        font = ImageFont.truetype("segoeui.ttf", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("arialbd.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    label = "THE HYPOCRITE"
    dummy_draw = ImageDraw.Draw(base)
    bbox = dummy_draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    logo = _load_logo_rgba(logo_h)
    logo_w = (logo.width + int(7 * scale)) if logo is not None else 0

    pill_w = pad_x * 2 + logo_w + text_w
    pill_h = max(logo_h, text_h) + pad_y * 2
    margin = max(10, int(14 * scale))

    x1 = max(4, w - pill_w - margin)
    y1 = max(4, h - pill_h - margin)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle(
        [x1, y1, x1 + pill_w, y1 + pill_h],
        radius=pill_h // 2,
        fill=(10, 9, 15, 210),
        outline=(217, 172, 89, 235),
        width=max(1, int(1.5 * scale)),
    )

    cursor_x = x1 + pad_x
    if logo is not None:
        ly = y1 + (pill_h - logo.height) // 2
        overlay.alpha_composite(logo, (cursor_x, ly))
        cursor_x += logo_w

    ty = y1 + (pill_h - text_h) // 2 - bbox[1]
    draw.text((cursor_x, ty), label, font=font, fill=(245, 212, 135, 248))

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    return cv2.cvtColor(np.array(combined), cv2.COLOR_RGB2BGR)


def embed_invisible_watermark_bgr(frame_bgr: np.ndarray, tag: str = "consent-verified") -> np.ndarray:
    """Embed a deterministic LSB payload in the blue channel of the top row."""
    out = frame_bgr.copy()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    digest = hashlib.sha256(f"{stamp}|{tag}".encode("utf-8")).hexdigest()[:16]
    payload = MAGIC_PREFIX + f"{stamp}|{digest}".encode("utf-8") + b"\x00"

    bits = []
    for byte in payload:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)

    flat_blue = out[:, :, 0].reshape(-1)
    if len(flat_blue) < len(bits):
        return out

    for i, bit in enumerate(bits):
        flat_blue[i] = (flat_blue[i] & 0xFE) | bit

    out[:, :, 0] = flat_blue.reshape(out.shape[:2])
    return out


def extract_invisible_watermark_bgr(frame_bgr: np.ndarray) -> Optional[str]:
    """Check if `frame_bgr` carries The Hypocrite's invisible steganographic signature."""
    flat_blue = frame_bgr[:, :, 0].reshape(-1)
    max_bytes = min(128, len(flat_blue) // 8)
    if max_bytes < len(MAGIC_PREFIX) + 4:
        return None

    raw = bytearray()
    for b_idx in range(max_bytes):
        val = 0
        base = b_idx * 8
        for k in range(8):
            val = (val << 1) | int(flat_blue[base + k] & 1)
        if val == 0:
            break
        raw.append(val)

    if bytes(raw).startswith(MAGIC_PREFIX):
        try:
            return bytes(raw[len(MAGIC_PREFIX):]).decode("utf-8", errors="replace")
        except Exception:
            return "verified"
    return None


def check_visible_badge_region(frame_bgr: np.ndarray) -> Tuple[bool, float]:
    """Heuristic check for The Hypocrite's gold-on-obsidian pill in bottom-right corner."""
    h, w = frame_bgr.shape[:2]
    if h < 80 or w < 140:
        return False, 0.0
    roi = frame_bgr[int(h * 0.82):, int(w * 0.58):]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Gold outline/text hue ~18..32 in OpenCV HSV (0..180), high saturation & value
    gold_mask = cv2.inRange(hsv, (15, 85, 130), (35, 255, 255))
    dark_mask = cv2.inRange(hsv, (0, 0, 0), (180, 120, 42))
    gold_ratio = float(np.count_nonzero(gold_mask)) / max(roi.size / 3.0, 1.0)
    dark_ratio = float(np.count_nonzero(dark_mask)) / max(roi.size / 3.0, 1.0)
    matched = (0.004 <= gold_ratio <= 0.14) and (dark_ratio >= 0.08)
    return matched, round(gold_ratio * 100, 2)
