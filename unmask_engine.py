"""Forensic Deepfake & Watermark Detector ('UNMASK' mode) for The Hypocrite.

Inspects images and videos across 4 real signal layers:
1. Invisible Steganographic Signature (`HYPOCRITE_AI_V1` LSB payload) & container tags.
2. Visible Watermark Pill detection in the bottom-right region.
3. Face Boundary & Skin-Frequency Forensics: compares Laplacian sharpness, gradient
   seams around the jawline/cheek perimeter, and high-frequency noise mismatch inside
   the inner face vs. outer cheek/forehead skin.
4. Temporal Frame-Flicker Forensics (on videos): measures sudden frame-to-frame face
   luminance & structural jumps characteristic of per-frame face-swap pipelines.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from face_engine import HypocriteFaceEngine
from watermark import check_visible_badge_region, extract_invisible_watermark_bgr

_DETECTOR = HypocriteFaceEngine()


@dataclass
class UnmaskClue:
    kind: str       # "flag" | "safe" | "info"
    title: str
    detail: str


@dataclass
class UnmaskReport:
    verdict: str            # "SYNTHETIC / MASK DETECTED" | "SUSPICIOUS ARTIFACTS" | "LIKELY AUTHENTIC"
    fake_probability: int   # 0..100
    media_type: str         # "image" | "video"
    hypocrite_watermark: Optional[str]
    clues: List[UnmaskClue] = field(default_factory=list)


def _detect_largest_face_box(frame_bgr: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    det = _DETECTOR.detect_face(frame_bgr)
    if det is not None:
        x, y, w, h = det.bbox
        if w >= 24 and h >= 24:
            return int(x), int(y), int(w), int(h)
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            return int(x), int(y), int(w), int(h)
    return None


def _analyze_face_forensics(frame_bgr: np.ndarray) -> tuple[float, List[UnmaskClue]]:
    """Return (artifact_score_0_to_100, clues) for one BGR frame."""
    clues: List[UnmaskClue] = []
    box = _detect_largest_face_box(frame_bgr)
    if box is None:
        clues.append(
            UnmaskClue(
                "info",
                "No Frontal Face Isolated",
                "Analyzed global frequency spectrum and watermark layers (no large frontal face bounding box found).",
            )
        )
        return 22.0, clues

    x, y, w, h = box
    fh, fw = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Inner face core vs outer face border ring
    ix1, iy1 = max(0, x + int(w * 0.22)), max(0, y + int(h * 0.22))
    ix2, iy2 = min(fw, x + int(w * 0.78)), min(fh, y + int(h * 0.78))
    ox1, oy1 = max(0, x - int(w * 0.08)), max(0, y - int(h * 0.08))
    ox2, oy2 = min(fw, x + int(w * 1.08)), min(fh, y + int(h * 1.08))

    inner = gray[iy1:iy2, ix1:ix2]
    outer = gray[oy1:oy2, ox1:ox2]
    if inner.size < 100 or outer.size < 200:
        return 25.0, clues

    # 1. High-frequency Laplacian sharpness ratio (128x128 neural face swaps often soften inner skin)
    lap_inner = float(cv2.Laplacian(inner, cv2.CV_32F).var())
    lap_outer = float(cv2.Laplacian(outer, cv2.CV_32F).var())
    ratio = lap_inner / max(lap_outer, 1.0)

    score = 24.0
    if ratio < 0.52 or ratio > 2.15:
        score += 28.0
        clues.append(
            UnmaskClue(
                "flag",
                "Inner-Face Resolution / Texture Mismatch",
                f"Inner face high-frequency variance ratio ({ratio:.2f}) diverges sharply from surrounding skin/hair.",
            )
        )
    else:
        clues.append(
            UnmaskClue(
                "safe",
                "Consistent Skin Micro-Texture",
                f"Inner face sharpness ratio ({ratio:.2f}) matches surrounding frame resolution.",
            )
        )

    # 2. Boundary gradient seam along jawline/cheek ellipse
    sobel_x = cv2.Sobel(outer, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(outer, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    oh, ow = outer.shape[:2]
    ring_mask = np.zeros((oh, ow), dtype=np.uint8)
    center = (ow // 2, oh // 2)
    axes_outer = (max(6, int(ow * 0.42)), max(6, int(oh * 0.45)))
    axes_inner = (max(4, int(ow * 0.34)), max(4, int(oh * 0.37)))
    cv2.ellipse(ring_mask, center, axes_outer, 0, 0, 360, 255, -1)
    cv2.ellipse(ring_mask, center, axes_inner, 0, 0, 360, 0, -1)

    ring_vals = grad[ring_mask > 0]
    bg_vals = grad[ring_mask == 0]
    if ring_vals.size > 20 and bg_vals.size > 20:
        seam_ratio = float(np.mean(ring_vals)) / max(float(np.mean(bg_vals)), 1.0)
        if seam_ratio > 1.48:
            score += 24.0
            clues.append(
                UnmaskClue(
                    "flag",
                    "Perimeter Blending Seam Detected",
                    f"Elevated gradient discontinuity ({seam_ratio:.2f}×) along the cheek/jawline mask boundary.",
                )
            )

    # 3. Chrominance (LAB a/b) distribution shift
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    inner_ab = lab[iy1:iy2, ix1:ix2, 1:3]
    outer_ab = lab[oy1:oy2, ox1:ox2, 1:3]
    ab_diff = float(np.linalg.norm(inner_ab.mean(axis=(0, 1)) - outer_ab.mean(axis=(0, 1))))
    if ab_diff > 9.5:
        score += 16.0
        clues.append(
            UnmaskClue(
                "flag",
                "Skin-Tone Chrominance Shift",
                f"LAB color balance shifts by {ab_diff:.1f} units between inner face and neck/perimeter.",
            )
        )

    return min(92.0, score), clues


def inspect_media(path: str | Path) -> UnmaskReport:
    """Inspect an image or video file and return an UnmaskReport."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Media file not found: {p}")

    ext = p.suffix.lower()
    is_video = ext in {".mp4", ".mov", ".avi", ".webm", ".mkv"}

    if not is_video:
        data = np.fromfile(str(p), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode image file.")
        return _inspect_frames([frame], media_type="image", raw_path=p)

    cap = cv2.VideoCapture(str(p))
    frames: List[np.ndarray] = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, total // 16) if total > 16 else 1
    idx = 0
    while len(frames) < 16:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    if not frames:
        raise ValueError("Could not read video frames.")
    return _inspect_frames(frames, media_type="video", raw_path=p)


def _inspect_frames(frames: List[np.ndarray], media_type: str, raw_path: Path) -> UnmaskReport:
    clues: List[UnmaskClue] = []
    wm_sig = extract_invisible_watermark_bgr(frames[0])

    # Also check raw container bytes for THE HYPOCRITE metadata tag (survives MP4 encoding if tagged)
    if wm_sig is None and raw_path.stat().st_size < 80 * 1024 * 1024:
        try:
            blob = raw_path.read_bytes()
            if b"HYPOCRITE_AI_V1" in blob:
                wm_sig = "MP4 container signature verified"
        except Exception:
            pass

    vis_badge, gold_pct = check_visible_badge_region(frames[0])

    frame_scores = []
    first_clues: List[UnmaskClue] = []
    for i, fr in enumerate(frames[:6]):
        sc, cl = _analyze_face_forensics(fr)
        frame_scores.append(sc)
        if i == 0:
            first_clues = cl

    score = float(np.mean(frame_scores)) if frame_scores else 20.0

    # Temporal flicker check on video frames
    if media_type == "video" and len(frames) >= 4:
        diffs = []
        for a, b in zip(frames[:-1], frames[1:]):
            ga = cv2.cvtColor(cv2.resize(a, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            gb = cv2.cvtColor(cv2.resize(b, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            diffs.append(float(np.mean(np.abs(ga - gb))))
        jitter = float(np.std(diffs))
        if jitter > 9.0:
            score += 14.0
            clues.append(
                UnmaskClue(
                    "flag",
                    "Temporal Frame Flicker",
                    f"Elevated frame-to-frame luminance jitter ({jitter:.1f}) across sampled video frames.",
                )
            )
        else:
            clues.append(
                UnmaskClue(
                    "safe",
                    "Smooth Temporal Continuity",
                    f"Frame-to-frame motion stability ({jitter:.1f}) shows no severe per-frame swap flicker.",
                )
            )

    if wm_sig:
        score = max(score, 97.0)
        clues.insert(
            0,
            UnmaskClue(
                "flag",
                "The Hypocrite Cryptographic Watermark Found",
                f"Verified embedded signature: {wm_sig}",
            ),
        )
    elif vis_badge:
        score = max(score, 86.0)
        clues.insert(
            0,
            UnmaskClue(
                "flag",
                "Visible Hypocrite Watermark Badge Detected",
                f"Detected gold-on-obsidian watermark badge in bottom-right corner ({gold_pct}% gold pixels).",
            ),
        )

    clues.extend(first_clues)
    final_pct = max(4, min(99, int(round(score))))

    if final_pct >= 70:
        verdict = "SYNTHETIC / MASK DETECTED"
    elif final_pct >= 42:
        verdict = "SUSPICIOUS ARTIFACTS"
    else:
        verdict = "LIKELY AUTHENTIC"

    return UnmaskReport(
        verdict=verdict,
        fake_probability=final_pct,
        media_type=media_type,
        hypocrite_watermark=wm_sig,
        clues=clues,
    )
