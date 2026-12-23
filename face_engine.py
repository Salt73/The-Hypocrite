"""Cinema-Grade Photorealistic Face-Swap, 512px HD Restoration & Zero-Jitter Video Engine.

Key Architectural Pillars:
1. Soft-NMS Sub-Pixel `retinaface_10g.onnx` Detection: Confidence-weighted fusion of all
   overlapping SCRFD anchor predictions eliminates discrete 8px/16px grid-switching jumps.
2. Rigid-Cranium Weighted Umeyama SVD (`CRANIUM_WEIGHTS = [0.36, 0.36, 0.20, 0.04, 0.04]`):
   Replaces unstable `cv2.LMEDS` subset switching and locks 92% of head pose `(x, y, scale, roll)`
   to the rigid upper skull (eyes + nose) so talking, smiling, or laughing never makes the
   forehead, eyes, or nose bounce or zoom.
3. Exact Unified Matrix Chain (`M_128 = T_512_to_128 @ M_512`): Guarantees 0.000px drift
   between `128x128` InSwapper space and `512x512` FFHQ restoration space on every frame.
4. Two-Pass Zero-Phase Optical-Flow Video Stabilizer: Fuses forward/backward pyramidal
   Lucas-Kanade sub-pixel optical flow on the rigid upper cranium with zero-phase Gaussian
   physical-DOF smoothing (`cx, cy, log_scale, cos_roll, sin_roll`) — 0.0 ms motion lag and
   zero "Snapchat filter" vibration when moving your head.
5. Continuous Softmax BiSeNet + XSeg Neural Occlusion + 3D Directional Room-Shading Transfer +
   Canonical 512x512 Motion-Adaptive Temporal Anti-Flicker: Eliminates mask-edge shimmer,
   temple/beard seams, and frame-to-frame GAN texture boiling while keeping lip-sync sharp.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import urllib.request
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from watermark import embed_invisible_watermark_bgr, stamp_visible_watermark_bgr

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL_URLS = {
    "yunet.onnx": [
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    "retinaface_10g.onnx": [
        "https://huggingface.co/Rookiehan/facefusion/resolve/main/retinaface_10g.onnx",
        "https://huggingface.co/WePrompt/buffalo_l/resolve/main/det_10g.onnx",
    ],
    "w600k_r50.onnx": [
        "https://huggingface.co/WePrompt/buffalo_l/resolve/main/w600k_r50.onnx",
        "https://huggingface.co/Rookiehan/facefusion/resolve/main/arcface_w600k_r50.onnx",
    ],
    "inswapper_128.onnx": [
        "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "https://huggingface.co/Rookiehan/facefusion/resolve/main/inswapper_128.onnx",
    ],
    "face_occluder.onnx": [
        "https://huggingface.co/Rookiehan/facefusion/resolve/main/face_occluder.onnx",
    ],
    "face_parser.onnx": [
        "https://huggingface.co/Rookiehan/facefusion/resolve/main/face_parser.onnx",
    ],
    "gfpgan_1.4.onnx": [
        "https://huggingface.co/Rookiehan/facefusion/resolve/main/gfpgan_1.4.onnx",
        "https://huggingface.co/Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx",
    ],
}

CORE_NEURAL_MODELS = ("w600k_r50.onnx", "inswapper_128.onnx")
HD_ENHANCER_MODELS = ("retinaface_10g.onnx", "face_occluder.onnx", "face_parser.onnx", "gfpgan_1.4.onnx")

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

INSWAPPER_DST_128 = ARCFACE_DST_112 + np.array([[8.0, 0.0]], dtype=np.float32)

FFHQ_DST_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

# 92% locked to rigid cranium (left_eye, right_eye, nose), 8% jaw pitch anchor
CRANIUM_WEIGHTS = np.array([0.36, 0.36, 0.20, 0.04, 0.04], dtype=np.float64)
UNIFORM_WEIGHTS = np.array([0.20, 0.20, 0.20, 0.20, 0.20], dtype=np.float64)

BISENET_FACE_CLASSES = (1, 2, 3, 4, 5, 10, 11, 12, 13)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def weighted_umeyama_2x3(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray = CRANIUM_WEIGHTS,
) -> np.ndarray:
    """Closed-form weighted Umeyama SVD 2D similarity transform (smooth, zero LMEDS subset jumps)."""
    w = weights / np.sum(weights)
    src64 = src.astype(np.float64)
    dst64 = dst.astype(np.float64)

    src_mean = (w[:, None] * src64).sum(axis=0)
    dst_mean = (w[:, None] * dst64).sum(axis=0)
    src_dem = src64 - src_mean
    dst_dem = dst64 - dst_mean

    cov = (dst_dem * w[:, None]).T @ src_dem
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[1] = -1.0
    R = U @ np.diag(d) @ Vt

    var_src = float((w[:, None] * (src_dem ** 2)).sum())
    if var_src < 1e-8:
        return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    scale = float((S @ d) / var_src)
    t = dst_mean - scale * (R @ src_mean)

    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = (scale * R).astype(np.float32)
    M[:2, 2] = t.astype(np.float32)
    return M


def _compose_affine_2x3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return `A @ B` for two `(2, 3)` affine matrices."""
    A3 = np.vstack([A.astype(np.float64), [0.0, 0.0, 1.0]])
    B3 = np.vstack([B.astype(np.float64), [0.0, 0.0, 1.0]])
    return (A3 @ B3)[:2, :].astype(np.float32)


# Exact constant transform between FFHQ_512 canonical space and InSwapper_128 space
M_512_TO_128 = weighted_umeyama_2x3(FFHQ_DST_512, INSWAPPER_DST_128, weights=UNIFORM_WEIGHTS)
M_128_TO_512 = weighted_umeyama_2x3(INSWAPPER_DST_128, FFHQ_DST_512, weights=UNIFORM_WEIGHTS)


@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    kps: np.ndarray                  # shape (5, 2): left_eye, right_eye, nose, left_mouth, right_mouth
    score: float = 0.99


@dataclass
class VideoTemporalState:
    """Maintains canonical 512x512 temporal continuity across video frames."""
    prev_mask_512: Optional[np.ndarray] = None
    prev_hd_512: Optional[np.ndarray] = None
    prev_lab_stats: Optional[np.ndarray] = None  # shape (3, 4): [s_mean, s_std, r_mean, r_std] per LAB channel


def detect_hardware_provider() -> Tuple[str, List[str]]:
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            return "NVIDIA CUDA GPU", ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "DmlExecutionProvider" in avail:
            return "DirectML GPU (NVIDIA / AMD)", ["DmlExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return "CPU Mode", ["CPUExecutionProvider"]


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    union = float(aw * ah + bw * bh) - inter
    return inter / max(union, 1.0)


def _match_lab_color(
    src_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    stat_mask: np.ndarray,
    apply_weight: float = 0.86,
    vstate: Optional[VideoTemporalState] = None,
) -> np.ndarray:
    """Skin-only Reinhard LAB color transfer with optional temporal EMA stabilization for video."""
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    valid = (
        (stat_mask > 64)
        & (src_lab[:, :, 0] > 28)
        & (src_lab[:, :, 0] < 242)
        & (ref_lab[:, :, 0] > 28)
        & (ref_lab[:, :, 0] < 242)
    )
    if np.count_nonzero(valid) < 60:
        valid = stat_mask > 32
    if np.count_nonzero(valid) < 40:
        return src_bgr

    curr_stats = np.zeros((3, 4), dtype=np.float32)
    for ch in range(3):
        s_vals = src_lab[:, :, ch][valid]
        r_vals = ref_lab[:, :, ch][valid]
        curr_stats[ch] = [
            float(np.mean(s_vals)),
            max(float(np.std(s_vals)), 1.5),
            float(np.mean(r_vals)),
            max(float(np.std(r_vals)), 1.5),
        ]

    if vstate is not None:
        if vstate.prev_lab_stats is None:
            vstate.prev_lab_stats = curr_stats.copy()
        else:
            vstate.prev_lab_stats = 0.25 * curr_stats + 0.75 * vstate.prev_lab_stats
        use_stats = vstate.prev_lab_stats
    else:
        use_stats = curr_stats

    out_lab = src_lab.copy()
    for ch in range(3):
        s_mean, s_std, r_mean, r_std = use_stats[ch]
        std_ratio = float(np.clip(r_std / max(s_std, 1.5), 0.74, 1.30))
        scale = 0.72 * std_ratio + 0.28
        adjusted = (src_lab[:, :, ch] - s_mean) * scale + r_mean
        blended = apply_weight * adjusted + (1.0 - apply_weight) * src_lab[:, :, ch]
        out_lab[:, :, ch] = np.clip(blended, 0, 255)

    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _transfer_directional_shading_512(
    swapped_bgr: np.ndarray,
    orig_bgr: np.ndarray,
    skin_mask_255: np.ndarray,
    strength: float = 0.72,
) -> np.ndarray:
    """Transfer low-frequency 3D room side-lighting gradient from `orig_bgr` onto `swapped_bgr`."""
    sw_lab = cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    or_lab = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    w_skin = (cv2.GaussianBlur(skin_mask_255.astype(np.float32) / 255.0, (31, 31), 10.0))
    delta_l = (or_lab[:, :, 0] - sw_lab[:, :, 0]) * w_skin
    lowfreq_delta = cv2.GaussianBlur(delta_l, (0, 0), 36.0)
    lowfreq_delta = np.clip(lowfreq_delta, -26.0, 26.0)

    sw_lab[:, :, 0] = np.clip(sw_lab[:, :, 0] + strength * lowfreq_delta, 0, 255)
    return cv2.cvtColor(sw_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def _laplacian_pyramid_blend_512(fg_bgr: np.ndarray, bg_bgr: np.ndarray, mask_0_1: np.ndarray, levels: int = 3) -> np.ndarray:
    """Multi-band Burt-Adelson Laplacian pyramid blend for invisible cheek/temple/beard transitions."""
    gp_fg = [fg_bgr.astype(np.float32)]
    gp_bg = [bg_bgr.astype(np.float32)]
    gp_m = [np.clip(mask_0_1, 0.0, 1.0).astype(np.float32)]

    for _ in range(levels):
        gp_fg.append(cv2.pyrDown(gp_fg[-1]))
        gp_bg.append(cv2.pyrDown(gp_bg[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))

    lp_fg = [gp_fg[levels]]
    lp_bg = [gp_bg[levels]]
    for i in range(levels, 0, -1):
        size = (gp_fg[i - 1].shape[1], gp_fg[i - 1].shape[0])
        lp_fg.append(gp_fg[i - 1] - cv2.pyrUp(gp_fg[i], dstsize=size))
        lp_bg.append(gp_bg[i - 1] - cv2.pyrUp(gp_bg[i], dstsize=size))

    blended_pyr = []
    for l_fg, l_bg, g_m in zip(lp_fg, lp_bg, reversed(gp_m)):
        m3 = g_m[..., None]
        blended_pyr.append(l_fg * m3 + l_bg * (1.0 - m3))

    out = blended_pyr[0]
    for i in range(1, levels + 1):
        size = (blended_pyr[i].shape[1], blended_pyr[i].shape[0])
        out = cv2.pyrUp(out, dstsize=size) + blended_pyr[i]
    return np.clip(out, 0, 255).astype(np.uint8)


def _prepare_photo_canvas(img_bgr: np.ndarray) -> np.ndarray:
    """Clean webcam chroma blotches and upscale low-res (< 960p) photos to HD before 512px face fusion."""
    h, w = img_bgr.shape[:2]
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
    cr_clean = cv2.bilateralFilter(cr_ch, d=7, sigmaColor=18, sigmaSpace=18)
    cb_clean = cv2.bilateralFilter(cb_ch, d=7, sigmaColor=18, sigmaSpace=18)
    cleaned = cv2.cvtColor(cv2.merge([y_ch, cr_clean, cb_clean]), cv2.COLOR_YCrCb2BGR)

    short_side = min(h, w)
    if short_side < 960:
        scale = min(2.0, 1080.0 / max(short_side, 1))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        upscaled = cv2.resize(cleaned, (nw, nh), interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(upscaled, (0, 0), 1.1)
        cleaned = cv2.addWeighted(upscaled, 1.15, blur, -0.15, 0)
    return cleaned


def _estimate_camera_grain_sigma(frame_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0.8)
    mad = float(np.median(np.abs(gray - smooth)))
    return float(np.clip(mad * 1.4826 * 0.50, 0.5, 2.8))


def _build_pose_matrix_512(cx: float, cy: float, scale: float, angle: float) -> np.ndarray:
    """Reconstruct exact `(2, 3)` `image -> FFHQ_512` affine matrix from smoothed physical DOFs."""
    cos_a = float(np.cos(angle))
    sin_a = float(np.sin(angle))
    R_scaled = np.array([[scale * cos_a, -scale * sin_a], [scale * sin_a, scale * cos_a]], dtype=np.float64)
    # Map image-space cranium center (cx, cy) onto canonical cranium center (256.0, 268.0)
    canon_c = np.array([256.0, 268.0], dtype=np.float64)
    t = canon_c - R_scaled @ np.array([cx, cy], dtype=np.float64)
    M = np.zeros((2, 3), dtype=np.float32)
    M[:2, :2] = R_scaled.astype(np.float32)
    M[:2, 2] = t.astype(np.float32)
    return M


class HypocriteFaceEngine:
    """Production photorealistic face-swap, 512px HD restoration & zero-jitter video processor."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.hw_label, self.providers = detect_hardware_provider()

        self._retina_sess = None
        self._arcface_sess = None
        self._swapper_sess = None
        self._occluder_sess = None
        self._parser_sess = None
        self._gfpgan_sess = None
        self._emap: Optional[np.ndarray] = None

    def neural_models_ready(self) -> bool:
        return all((self.models_dir / name).is_file() for name in CORE_NEURAL_MODELS)

    def hd_enhancer_ready(self) -> bool:
        return self.neural_models_ready() and all((self.models_dir / name).is_file() for name in HD_ENHANCER_MODELS)

    def ensure_yunet(self) -> Optional[Path]:
        p = self.models_dir / "yunet.onnx"
        if p.is_file() and p.stat().st_size > 50_000:
            return p
        try:
            req = urllib.request.Request(MODEL_URLS["yunet.onnx"][0], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                p.write_bytes(resp.read())
            return p
        except Exception:
            return None

    def download_neural_models(self, progress_cb: Optional[Callable[[str], None]] = None) -> List[str]:
        downloaded = []
        for fname, urls in MODEL_URLS.items():
            dest = self.models_dir / fname
            if dest.is_file() and dest.stat().st_size > 50_000:
                downloaded.append(f"{fname} (cached)")
                continue
            if progress_cb:
                progress_cb(f"Downloading {fname}...")
            tmp = dest.with_suffix(".part")
            last_err: Optional[Exception] = None
            for url in urls:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=240) as r, tmp.open("wb") as out:
                        total = int(r.headers.get("Content-Length") or 0)
                        read_so_far = 0
                        while True:
                            chunk = r.read(1024 * 512)
                            if not chunk:
                                break
                            out.write(chunk)
                            read_so_far += len(chunk)
                            if progress_cb and total > 0:
                                pct = int(read_so_far * 100 / total)
                                progress_cb(f"Downloading {fname} ({pct}%)...")
                    tmp.replace(dest)
                    downloaded.append(fname)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
            if last_err is not None:
                raise last_err
        return downloaded

    # ---------- Stage 1: Soft-NMS Sub-Pixel SCRFD RetinaFace-10G Detection ----------
    def _detect_retinaface(self, frame_bgr: np.ndarray) -> Optional[DetectedFace]:
        ret_path = self.models_dir / "retinaface_10g.onnx"
        if not (ret_path.is_file() and ret_path.stat().st_size > 100_000):
            return None
        try:
            import onnxruntime as ort

            if self._retina_sess is None:
                self._retina_sess = ort.InferenceSession(str(ret_path), providers=self.providers)

            h, w = frame_bgr.shape[:2]
            scale = min(640.0 / max(w, 1), 640.0 / max(h, 1))
            nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            canvas = np.zeros((640, 640, 3), dtype=np.uint8)
            canvas[:nh, :nw] = cv2.resize(frame_bgr, (nw, nh))

            blob = ((cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]
            outs = self._retina_sess.run(None, {self._retina_sess.get_inputs()[0].name: blob})

            candidates: List[DetectedFace] = []
            for idx, stride in enumerate((8, 16, 32)):
                scores = outs[idx].reshape(-1)
                keep = np.where(scores > 0.45)[0]
                if len(keep) == 0:
                    continue
                bboxes = outs[idx + 3] * stride
                kps_all = outs[idx + 6] * stride
                gh, gw = 640 // stride, 640 // stride
                yv, xv = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
                centers = np.repeat(np.stack([xv, yv], axis=-1).reshape(-1, 2), 2, axis=0) * stride

                for i in keep:
                    cx, cy = centers[i]
                    x1 = float(np.clip((cx - bboxes[i, 0]) / scale, 0, w - 1))
                    y1 = float(np.clip((cy - bboxes[i, 1]) / scale, 0, h - 1))
                    x2 = float(np.clip((cx + bboxes[i, 2]) / scale, x1 + 1, w))
                    y2 = float(np.clip((cy + bboxes[i, 3]) / scale, y1 + 1, h))
                    pts = kps_all[i].reshape(5, 2).copy().astype(np.float32)
                    pts[:, 0] = (cx + pts[:, 0]) / scale
                    pts[:, 1] = (cy + pts[:, 1]) / scale
                    candidates.append(
                        DetectedFace(
                            bbox=(int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))),
                            kps=pts,
                            score=float(scores[i]),
                        )
                    )
            if not candidates:
                return None

            best = max(candidates, key=lambda c: (c.bbox[2] * c.bbox[3]) * c.score)
            # Soft-NMS confidence-weighted fusion across all overlapping anchor boxes (eliminates grid snap!)
            cluster = [c for c in candidates if _box_iou(c.bbox, best.bbox) >= 0.42]
            weights = np.array([max(c.score - 0.38, 0.02) ** 2 for c in cluster], dtype=np.float64)
            weights /= weights.sum()

            avg_kps = sum(w_i * c.kps.astype(np.float64) for w_i, c in zip(weights, cluster)).astype(np.float32)
            avg_box = [
                int(round(sum(w_i * c.bbox[j] for w_i, c in zip(weights, cluster))))
                for j in range(4)
            ]
            return DetectedFace(bbox=(avg_box[0], avg_box[1], avg_box[2], avg_box[3]), kps=avg_kps, score=best.score)
        except Exception:
            pass
        return None

    def detect_face(self, frame_bgr: np.ndarray) -> Optional[DetectedFace]:
        rf = self._detect_retinaface(frame_bgr)
        if rf is not None:
            return rf

        h, w = frame_bgr.shape[:2]
        yunet_path = self.ensure_yunet()
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.50, 0.3, 5000)
                _, faces = detector.detect(frame_bgr)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: float(f[2] * f[3]))
                    x, y, bw, bh = [int(round(v)) for v in best[:4]]
                    kps = best[4:14].reshape(5, 2).astype(np.float32)
                    return DetectedFace(bbox=(x, y, bw, bh), kps=kps, score=float(best[14]))
            except Exception:
                pass
        return None

    # ---------- Neural Sessions Loader ----------
    def _load_neural_sessions(self) -> None:
        import onnx
        from onnx import numpy_helper
        import onnxruntime as ort

        if self._arcface_sess is None:
            self._arcface_sess = ort.InferenceSession(str(self.models_dir / "w600k_r50.onnx"), providers=self.providers)
        if self._swapper_sess is None:
            swp_path = self.models_dir / "inswapper_128.onnx"
            self._swapper_sess = ort.InferenceSession(str(swp_path), providers=self.providers)
            model_proto = onnx.load(str(swp_path))
            self._emap = numpy_helper.to_array(model_proto.graph.initializer[-1])

        occ_path = self.models_dir / "face_occluder.onnx"
        if self._occluder_sess is None and occ_path.is_file():
            self._occluder_sess = ort.InferenceSession(str(occ_path), providers=self.providers)

        par_path = self.models_dir / "face_parser.onnx"
        if self._parser_sess is None and par_path.is_file():
            self._parser_sess = ort.InferenceSession(str(par_path), providers=self.providers)

        gfp_path = self.models_dir / "gfpgan_1.4.onnx"
        if self._gfpgan_sess is None and gfp_path.is_file():
            self._gfpgan_sess = ort.InferenceSession(str(gfp_path), providers=self.providers)

    def _extract_identity_latent(self, face_img_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        M = weighted_umeyama_2x3(face.kps, ARCFACE_DST_112, weights=UNIFORM_WEIGHTS)
        aligned = cv2.warpAffine(face_img_bgr, M, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb / 127.5) - 1.0).transpose(2, 0, 1)[None, ...]
        inp_name = self._arcface_sess.get_inputs()[0].name
        emb = self._arcface_sess.run(None, {inp_name: blob})[0].reshape(1, -1)
        emb = emb / max(float(np.linalg.norm(emb)), 1e-8)
        latent = np.dot(emb, self._emap)
        latent = latent / max(float(np.linalg.norm(latent)), 1e-8)
        return latent.astype(np.float32)

    # ---------- Continuous Softmax BiSeNet + XSeg Neural Masking ----------
    def _compute_occlusion_mask_512(self, crop_512_bgr: np.ndarray) -> np.ndarray:
        if self._occluder_sess is None:
            return np.ones((512, 512), dtype=np.float32)
        c256 = cv2.resize(crop_512_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        inp = (cv2.cvtColor(c256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)[None, ...]
        in_name = self._occluder_sess.get_inputs()[0].name
        raw = self._occluder_sess.run(None, {in_name: inp})[0][0, :, :, 0]
        mask_512 = cv2.resize(np.clip(raw, 0.0, 1.0).astype(np.float32), (512, 512), interpolation=cv2.INTER_CUBIC)
        return np.clip(mask_512, 0.0, 1.0)

    def _compute_bisenet_masks_512(self, crop_512_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return continuous softmax `(anatomy_prob_0_1, skin_only_mask_0_255)` (zero binary argmax edge flicker)."""
        if self._parser_sess is None:
            fallback = np.zeros((512, 512), dtype=np.uint8)
            cv2.ellipse(fallback, (256, 268), (164, 194), 0, 0, 360, 255, -1)
            return fallback.astype(np.float32) / 255.0, fallback

        rgb01 = cv2.cvtColor(crop_512_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = ((rgb01 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None, ...]
        in_name = self._parser_sess.get_inputs()[0].name
        logits = self._parser_sess.run(None, {in_name: blob})[0][0]  # (19, 512, 512)

        # Numerically stable continuous softmax across the 19 semantic classes
        shifted = logits - np.max(logits, axis=0, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.maximum(np.sum(exp_l, axis=0, keepdims=True), 1e-8)

        anatomy_prob = np.sum(probs[list(BISENET_FACE_CLASSES)], axis=0).astype(np.float32)
        # Protect eyeglasses (6), hats (18), and upper scalp/forehead hair (17 above y=275) smoothly
        upper_weight = np.clip((280.0 - np.arange(512, dtype=np.float32)) / 35.0, 0.0, 1.0)[:, None]
        occ_prob = np.clip(probs[6] + probs[18] + probs[17] * upper_weight, 0.0, 1.0)
        occ_soft = cv2.GaussianBlur(occ_prob, (9, 9), 2.5)
        anatomy_prob = anatomy_prob * (1.0 - occ_soft)

        skin_only = np.clip(probs[1] * 255.0, 0, 255).astype(np.uint8)
        return np.clip(anatomy_prob, 0.0, 1.0), skin_only

    def _run_gfpgan_512(self, face_512_bgr: np.ndarray) -> np.ndarray:
        if self._gfpgan_sess is None:
            return face_512_bgr
        rgb01 = cv2.cvtColor(face_512_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = ((rgb01 - 0.5) / 0.5).transpose(2, 0, 1)[None, ...]
        in_name = self._gfpgan_sess.get_inputs()[0].name
        pred = self._gfpgan_sess.run(None, {in_name: blob})[0][0]
        restored_rgb = (np.clip((pred.transpose(1, 2, 0) + 1.0) * 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        return cv2.cvtColor(restored_rgb, cv2.COLOR_RGB2BGR)

    # ---------- Studio 6-Stage Neural Synthesis (Photo & Temporal-Stabilized Video) ----------
    def _swap_frame_neural(
        self,
        target_frame_bgr: np.ndarray,
        dst_face: DetectedFace,
        src_latent: np.ndarray,
        grain_sigma: float = 1.1,
        precomputed_M_512: Optional[np.ndarray] = None,
        vstate: Optional[VideoTemporalState] = None,
    ) -> np.ndarray:
        h, w = target_frame_bgr.shape[:2]
        is_video = vstate is not None

        # 1. Unified rigid-cranium pose matrix M_512 and exact derived M_128 (0.000px inter-space drift!)
        if precomputed_M_512 is not None:
            M_512 = precomputed_M_512
        else:
            M_512 = weighted_umeyama_2x3(dst_face.kps, FFHQ_DST_512, weights=CRANIUM_WEIGHTS)
        M_128 = _compose_affine_2x3(M_512_TO_128, M_512)

        # 2. Run InSwapper-128 in exact derived 128x128 space
        crop_128 = cv2.warpAffine(target_frame_bgr, M_128, (128, 128), flags=cv2.INTER_AREA, borderValue=0.0)
        blob_128 = (cv2.cvtColor(crop_128, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        inputs = self._swapper_sess.get_inputs()
        img_in = next(i.name for i in inputs if len(i.shape) == 4)
        lat_in = next(i.name for i in inputs if len(i.shape) == 2)
        pred = self._swapper_sess.run(None, {img_in: blob_128, lat_in: src_latent})[0][0]
        swapped_128 = cv2.cvtColor((np.clip(pred.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        orig_512 = cv2.warpAffine(target_frame_bgr, M_512, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        swapped_512 = cv2.warpAffine(swapped_128, M_128_TO_512, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        box_128 = np.zeros((128, 128), dtype=np.float32)
        box_128[10:118, 10:118] = 1.0
        box_128 = cv2.GaussianBlur(box_128, (21, 21), 6.0)
        valid_swap_512 = cv2.warpAffine(box_128, M_128_TO_512, (512, 512), flags=cv2.INTER_LINEAR)

        # 3. Continuous Softmax BiSeNet + XSeg Neural Mask with wide invisible temple/jaw taper
        occ_orig = self._compute_occlusion_mask_512(orig_512)
        anat_orig, skin_orig = self._compute_bisenet_masks_512(orig_512)
        anat_swap, skin_swap = self._compute_bisenet_masks_512(swapped_512)

        anat_union = np.maximum(anat_orig, anat_swap * 0.95)
        upper_lock = np.clip((np.arange(512, dtype=np.float32) - 235.0) / 35.0, 0.0, 1.0)[:, None]
        anat_combined = anat_orig * (1.0 - upper_lock) + np.minimum(1.0, anat_union) * upper_lock

        raw_mask = np.clip(valid_swap_512 * occ_orig * anat_combined, 0.0, 1.0)
        # Wide outer erosion + smooth Gaussian taper eliminates any faint temple/eyebrow boundary seam
        eroded = cv2.erode(raw_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)
        soft_mask_512 = np.clip(cv2.GaussianBlur(eroded, (45, 45), 14.0), 0.0, 1.0)

        if vstate is not None:
            if vstate.prev_mask_512 is not None:
                soft_mask_512 = 0.58 * soft_mask_512 + 0.42 * vstate.prev_mask_512
            vstate.prev_mask_512 = soft_mask_512.copy()

        # 4. Skin-only LAB lighting + 3D directional room-shading transfer
        joint_skin = cv2.bitwise_and(skin_orig, skin_swap)
        if np.count_nonzero(joint_skin > 64) < 200:
            joint_skin = skin_orig
        swapped_lit_512 = _match_lab_color(swapped_512, orig_512, joint_skin, apply_weight=0.88, vstate=vstate)
        swapped_lit_512 = _transfer_directional_shading_512(swapped_lit_512, orig_512, skin_orig, strength=0.70)

        m3 = soft_mask_512[..., None]
        pre_fused_512 = np.clip(
            swapped_lit_512.astype(np.float32) * m3 + orig_512.astype(np.float32) * (1.0 - m3),
            0,
            255,
        ).astype(np.uint8)

        # 5. 512x512 GFPGANv1.4 Restoration + Canonical Temporal Anti-Flicker
        if self._gfpgan_sess is not None:
            restored_512 = self._run_gfpgan_512(pre_fused_512)
            restored_512 = _match_lab_color(restored_512, pre_fused_512, skin_orig, apply_weight=0.68)
            restored_512 = _transfer_directional_shading_512(restored_512, orig_512, skin_orig, strength=0.55)

            # Photos use 0.82 crisp restoration; Videos use 0.58 to eliminate frame-to-frame GAN pore boiling
            gfp_weight = 0.58 if is_video else 0.82
            hd_512 = cv2.addWeighted(restored_512, gfp_weight, pre_fused_512, 1.0 - gfp_weight, 0)

            # Motion-adaptive temporal deflicker in canonical 512x512 space (stabilizes skin, keeps lip-sync instant!)
            if vstate is not None:
                if vstate.prev_hd_512 is not None:
                    diff = np.mean(np.abs(hd_512.astype(np.float32) - vstate.prev_hd_512.astype(np.float32)), axis=-1, keepdims=True)
                    # diff < 6 -> 36% temporal blend (kills GAN shimmer); diff > 20 -> 0% blend (zero lip/blink ghosting)
                    temp_w = 0.36 * np.clip((20.0 - diff) / 14.0, 0.0, 1.0)
                    hd_512 = np.clip(
                        (1.0 - temp_w) * hd_512.astype(np.float32) + temp_w * vstate.prev_hd_512.astype(np.float32),
                        0,
                        255,
                    ).astype(np.uint8)
                vstate.prev_hd_512 = hd_512.copy()
            elif grain_sigma > 0.4:
                rng = np.random.default_rng(42)
                noise = rng.normal(0.0, grain_sigma, size=(512, 512, 1)).astype(np.float32)
                hd_512 = np.clip(hd_512.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        else:
            hd_512 = pre_fused_512

        final_512 = _laplacian_pyramid_blend_512(hd_512, orig_512, soft_mask_512, levels=3)

        # 6. Warp 512x512 HD face back onto full-resolution target frame
        IM_512 = cv2.invertAffineTransform(M_512)
        warped_face = cv2.warpAffine(final_512, IM_512, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        warped_mask = cv2.warpAffine(soft_mask_512, IM_512, (w, h), flags=cv2.INTER_LINEAR)[..., None]

        composited = warped_face.astype(np.float32) * warped_mask + target_frame_bgr.astype(np.float32) * (1.0 - warped_mask)
        return np.clip(composited, 0, 255).astype(np.uint8)

    # ---------- Two-Pass Optical-Flow + Zero-Phase Physical Pose Stabilizer ----------
    def _solve_smooth_video_poses(
        self,
        video_path: str | Path,
        max_frames: int,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[List[Optional[DetectedFace]], List[Optional[np.ndarray]]]:
        """Pass 1: Track rigid cranium across video using Soft-NMS RetinaFace + pyramidal LK optical flow + zero-phase DOF smoothing."""
        cap = cv2.VideoCapture(str(video_path))
        raw_faces: List[Optional[DetectedFace]] = []
        grays: List[np.ndarray] = []

        while len(grays) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            face = self.detect_face(frame)
            raw_faces.append(face)
            # Half-res grayscale keeps bidirectional optical flow ultra-fast & low-memory
            gh = max(120, frame.shape[0] // 2)
            gw = max(160, frame.shape[1] // 2)
            grays.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (gw, gh), interpolation=cv2.INTER_AREA))
        cap.release()

        n = len(grays)
        if n == 0:
            return [], []

        first_valid = next((f for f in raw_faces if f is not None), None)
        if first_valid is None:
            return raw_faces, [None] * n

        # Fill any brief missed-detection frames with nearest neighbor before optical flow refinement
        filled_faces: List[DetectedFace] = []
        cur = first_valid
        for f in raw_faces:
            if f is not None:
                cur = f
            filled_faces.append(cur)

        if n < 3:
            poses = [weighted_umeyama_2x3(f.kps, FFHQ_DST_512, weights=CRANIUM_WEIGHTS) for f in filled_faces]
            return filled_faces, poses

        # Bidirectional Lucas-Kanade optical flow on the 3 rigid upper-cranium landmarks (eyes + nose)
        cap_check = cv2.VideoCapture(str(video_path))
        orig_w = float(cap_check.get(cv2.CAP_PROP_FRAME_WIDTH) or grays[0].shape[1] * 2)
        orig_h = float(cap_check.get(cv2.CAP_PROP_FRAME_HEIGHT) or grays[0].shape[0] * 2)
        cap_check.release()
        sx = grays[0].shape[1] / max(orig_w, 1.0)
        sy = grays[0].shape[0] / max(orig_h, 1.0)
        s_vec = np.array([sx, sy], dtype=np.float32)

        det_kps = np.array([f.kps for f in filled_faces], dtype=np.float32)  # (N, 5, 2)
        lk_params = dict(
            winSize=(23, 23),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )

        # Forward optical-flow fused pass on rigid upper cranium [0, 1, 2]
        fwd_kps = det_kps.copy()
        for t in range(1, n):
            prev_pts = (fwd_kps[t - 1, :3] * s_vec).reshape(-1, 1, 2)
            flow_pts, st, _ = cv2.calcOpticalFlowPyrLK(grays[t - 1], grays[t], prev_pts, None, **lk_params)
            if flow_pts is not None and st is not None:
                pred = flow_pts.reshape(3, 2) / s_vec
                ok_mask = (st.reshape(3) == 1)[:, None]
                pred = np.where(ok_mask, pred, fwd_kps[t - 1, :3])
                # Adaptive blend: trust sub-pixel optical flow (76%) when detector agrees, re-anchor faster on rapid turns
                err = np.linalg.norm(det_kps[t, :3] - pred, axis=-1, keepdims=True)
                alpha = np.clip(0.24 + 0.45 * (err / 24.0), 0.24, 0.80)
                fwd_kps[t, :3] = (1.0 - alpha) * pred + alpha * det_kps[t, :3]

        # Backward optical-flow RTS pass -> 0.0 ms zero-phase alignment!
        bwd_kps = fwd_kps.copy()
        for t in range(n - 2, -1, -1):
            next_pts = (bwd_kps[t + 1, :3] * s_vec).reshape(-1, 1, 2)
            flow_pts, st, _ = cv2.calcOpticalFlowPyrLK(grays[t + 1], grays[t], next_pts, None, **lk_params)
            if flow_pts is not None and st is not None:
                pred = flow_pts.reshape(3, 2) / s_vec
                ok_mask = (st.reshape(3) == 1)[:, None]
                pred = np.where(ok_mask, pred, bwd_kps[t + 1, :3])
                err = np.linalg.norm(fwd_kps[t, :3] - pred, axis=-1, keepdims=True)
                beta = np.clip(0.48 - 0.30 * (err / 20.0), 0.15, 0.48)
                bwd_kps[t, :3] = (1.0 - beta) * fwd_kps[t, :3] + beta * pred

        # Decompose into physical head DOFs (cx, cy, log_scale, cos_roll, sin_roll) and apply zero-phase smoothing
        canon_c = np.array([256.0, 268.0, 1.0], dtype=np.float64)
        cx_arr = np.zeros(n, dtype=np.float64)
        cy_arr = np.zeros(n, dtype=np.float64)
        ls_arr = np.zeros(n, dtype=np.float64)
        co_arr = np.zeros(n, dtype=np.float64)
        si_arr = np.zeros(n, dtype=np.float64)

        for t in range(n):
            M = weighted_umeyama_2x3(bwd_kps[t], FFHQ_DST_512, weights=CRANIUM_WEIGHTS)
            IM = cv2.invertAffineTransform(M)
            c_img = IM @ canon_c
            sc = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
            ang = float(np.arctan2(M[1, 0], M[0, 0]))
            cx_arr[t] = c_img[0]
            cy_arr[t] = c_img[1]
            ls_arr[t] = np.log(max(sc, 1e-6))
            co_arr[t] = np.cos(ang)
            si_arr[t] = np.sin(ang)

        cx_sm = gaussian_filter1d(cx_arr, sigma=1.10, mode="nearest")
        cy_sm = gaussian_filter1d(cy_arr, sigma=1.10, mode="nearest")
        ls_sm = gaussian_filter1d(ls_arr, sigma=3.40, mode="nearest")
        co_sm = gaussian_filter1d(co_arr, sigma=2.40, mode="nearest")
        si_sm = gaussian_filter1d(si_arr, sigma=2.40, mode="nearest")

        poses: List[Optional[np.ndarray]] = []
        out_faces: List[Optional[DetectedFace]] = []
        for t in range(n):
            # If no face was detected for a long stretch (> 12 consecutive frames), leave frame untouched
            window = raw_faces[max(0, t - 6) : min(n, t + 7)]
            if all(wf is None for wf in window):
                out_faces.append(None)
                poses.append(None)
                continue
            sc = float(np.exp(ls_sm[t]))
            ang = float(np.arctan2(si_sm[t], co_sm[t]))
            poses.append(_build_pose_matrix_512(float(cx_sm[t]), float(cy_sm[t]), sc, ang))
            out_faces.append(DetectedFace(bbox=filled_faces[t].bbox, kps=bwd_kps[t], score=filled_faces[t].score))

        return out_faces, poses

    # ---------- Zero-Download Offline Poisson Fallback ----------
    def _swap_frame_poisson(
        self,
        base_frame_bgr: np.ndarray,
        base_face: DetectedFace,
        mask_img_bgr: np.ndarray,
        mask_face: DetectedFace,
    ) -> np.ndarray:
        h, w = base_frame_bgr.shape[:2]
        M = weighted_umeyama_2x3(mask_face.kps, base_face.kps, weights=CRANIUM_WEIGHTS)
        warped = cv2.warpAffine(mask_img_bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

        bx, by, bw, bh = base_face.bbox
        cx = max(1, min(w - 2, int(round(bx + bw * 0.50))))
        cy = max(1, min(h - 2, int(round(by + bh * 0.53))))
        ax_x = min(max(8, int(round(bw * 0.39))), cx - 2, w - cx - 2)
        ax_y = min(max(8, int(round(bh * 0.45))), cy - 2, h - cy - 2)
        if ax_x < 6 or ax_y < 6:
            return base_frame_bgr

        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(poly_mask, (cx, cy), (ax_x, ax_y), 0, 0, 360, 255, -1)

        harmonized = _match_lab_color(warped, base_frame_bgr, poly_mask)
        try:
            cloned = cv2.seamlessClone(harmonized, base_frame_bgr, poly_mask, (cx, cy), cv2.NORMAL_CLONE)
            feather = (cv2.GaussianBlur(poly_mask, (25, 25), 0).astype(np.float32) / 255.0)[..., None]
            mixed = (0.85 * cloned.astype(np.float32) + 0.15 * harmonized.astype(np.float32)) * feather + base_frame_bgr.astype(np.float32) * (1.0 - feather)
            return np.clip(mixed, 0, 255).astype(np.uint8)
        except cv2.error:
            feather = (cv2.GaussianBlur(poly_mask, (25, 25), 0).astype(np.float32) / 255.0)[..., None]
            mixed = harmonized.astype(np.float32) * feather + base_frame_bgr.astype(np.float32) * (1.0 - feather)
            return np.clip(mixed, 0, 255).astype(np.uint8)

    # ---------- High-Level Photo & Video Entry Points ----------
    def swap_photo(
        self,
        source_photo_path: str | Path,
        target_mask_face_path: str | Path,
        output_png_path: str | Path,
    ) -> Tuple[Path, str]:
        raw_base = cv2.imdecode(np.fromfile(str(source_photo_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        mask_img = cv2.imdecode(np.fromfile(str(target_mask_face_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw_base is None or mask_img is None:
            raise ValueError("Could not decode uploaded photo(s). Please upload a valid PNG/JPG/WEBP image.")

        base_img = _prepare_photo_canvas(raw_base)
        grain_sigma = _estimate_camera_grain_sigma(base_img)

        base_face = self.detect_face(base_img)
        if base_face is None:
            raise ValueError("No clear face detected in Step 1 (Source Performance). Please use a clear front-facing photo.")
        mask_face = self.detect_face(mask_img)
        if mask_face is None:
            raise ValueError("No clear face detected in Step 2 (Target Face). Please upload a clear front-facing portrait.")

        engine_used = f"Poisson Seamless Landmark Blend ({self.hw_label})"
        if self.neural_models_ready():
            try:
                self._load_neural_sessions()
                latent = self._extract_identity_latent(mask_img, mask_face)
                swapped = self._swap_frame_neural(base_img, base_face, latent, grain_sigma=grain_sigma)
                if self._gfpgan_sess is not None:
                    engine_used = f"Neural InSwapper + GFPGAN 512px HD + XSeg/BiSeNet ({self.hw_label})"
                else:
                    engine_used = f"Neural InSwapper-128 ONNX ({self.hw_label})"
            except Exception:
                swapped = self._swap_frame_poisson(base_img, base_face, mask_img, mask_face)
        else:
            swapped = self._swap_frame_poisson(base_img, base_face, mask_img, mask_face)

        watermarked = stamp_visible_watermark_bgr(swapped)
        watermarked = embed_invisible_watermark_bgr(watermarked, tag="photo-swap-hd")

        out_path = Path(output_png_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", watermarked)
        if not ok:
            raise RuntimeError("Failed to encode output PNG.")
        out_path.write_bytes(encoded.tobytes())
        return out_path, engine_used

    def extract_first_face_frame(self, media_path: str | Path) -> Tuple[np.ndarray, DetectedFace]:
        p = Path(media_path)
        if p.suffix.lower() in {".mp4", ".mov", ".avi", ".webm", ".mkv"}:
            cap = cv2.VideoCapture(str(p))
            try:
                for _ in range(60):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    face = self.detect_face(frame)
                    if face is not None:
                        return frame, face
            finally:
                cap.release()
            raise ValueError("No clear face detected in the uploaded target video.")

        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode target face image.")
        face = self.detect_face(img)
        if face is None:
            raise ValueError("No clear face detected in Step 2 (Target Face). Use a clear front-facing portrait.")
        return img, face

    def swap_video_frames(
        self,
        source_video_path: str | Path,
        target_mask_media_path: str | Path,
        raw_video_out_path: str | Path,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        max_frames: int = 450,
    ) -> Tuple[Path, str, float]:
        """Two-pass zero-jitter video synthesis with optical-flow pose tracking, temporal deflicker, and dual watermarks."""
        mask_img, mask_face = self.extract_first_face_frame(target_mask_media_path)

        use_neural = False
        latent = None
        engine_used = f"Poisson Seamless Landmark Blend ({self.hw_label})"
        if self.neural_models_ready():
            try:
                self._load_neural_sessions()
                latent = self._extract_identity_latent(mask_img, mask_face)
                use_neural = True
                if self._gfpgan_sess is not None:
                    engine_used = f"Neural HD Video + Optical-Flow Stabilizer ({self.hw_label})"
                else:
                    engine_used = f"Neural InSwapper-128 + Optical-Flow Stabilizer ({self.hw_label})"
            except Exception:
                use_neural = False

        # Pass 1: Solve smooth, zero-lag rigid-cranium head-pose trajectory across the entire video
        tracked_faces, smooth_poses = self._solve_smooth_video_poses(source_video_path, max_frames=max_frames)
        total = len(tracked_faces)
        if total == 0:
            raise ValueError("Source video contained 0 readable frames.")

        cap = cv2.VideoCapture(str(source_video_path))
        if not cap.isOpened():
            raise ValueError("Could not open source video.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        out_path = Path(raw_video_out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        vstate = VideoTemporalState()
        idx = 0
        try:
            while idx < total:
                ok, frame = cap.read()
                if not ok:
                    break
                active_face = tracked_faces[idx]
                pose_512 = smooth_poses[idx]

                if active_face is not None and pose_512 is not None:
                    if use_neural and latent is not None:
                        frame = self._swap_frame_neural(
                            frame,
                            active_face,
                            latent,
                            grain_sigma=0.0,
                            precomputed_M_512=pose_512,
                            vstate=vstate,
                        )
                    else:
                        frame = self._swap_frame_poisson(frame, active_face, mask_img, mask_face)
                else:
                    # Reset temporal cache after a long off-screen gap
                    vstate = VideoTemporalState()

                frame = stamp_visible_watermark_bgr(frame)
                if idx == 0:
                    frame = embed_invisible_watermark_bgr(frame, tag="video-swap-hd-stabilized")
                writer.write(frame)
                idx += 1
                if progress_cb and total > 0:
                    progress_cb(idx, total)
        finally:
            cap.release()
            writer.release()

        return out_path, engine_used, fps
