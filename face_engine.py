"""Face-Swap Engine for The Hypocrite (GPU Neural ONNX + Instant Poisson Seamless Fallback).

Supports:
1. Neural ONNX Face Swap (`YuNet` 5-pt detector + `ArcFace w600k_r50` + `inswapper_128.onnx`)
   running on NVIDIA CUDA (`CUDAExecutionProvider`), AMD/Intel DirectML (`DmlExecutionProvider`),
   or CPU (`CPUExecutionProvider`).
2. Instant Zero-Download Fallback: 5-point similarity landmark alignment + Reinhard LAB
   skin-tone harmonization + OpenCV `cv2.seamlessClone` (Poisson gradient-domain blending)
   so photo & video face swapping works immediately even before downloading ~550 MB weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import urllib.request
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from watermark import embed_invisible_watermark_bgr, stamp_visible_watermark_bgr

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODEL_URLS = {
    "yunet.onnx": [
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    "w600k_r50.onnx": [
        "https://huggingface.co/WePrompt/buffalo_l/resolve/main/w600k_r50.onnx",
        "https://huggingface.co/DavidHoa/buffalo_l/resolve/main/w600k_r50.onnx",
    ],
    "inswapper_128.onnx": [
        "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
        "https://huggingface.co/thebiglaskowski/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    ],
}

# Standard 5-point ArcFace reference landmarks for 112x112 alignment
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


@dataclass
class DetectedFace:
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    kps: np.ndarray                  # shape (5, 2): left_eye, right_eye, nose, left_mouth, right_mouth
    score: float = 0.99


def detect_hardware_provider() -> Tuple[str, List[str]]:
    """Return human-readable hardware badge and ordered ONNX Runtime providers."""
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if "CUDAExecutionProvider" in avail:
            return "NVIDIA CUDA GPU", ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if "DmlExecutionProvider" in avail:
            return "DirectML GPU (NVIDIA / AMD)", ["DmlExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return "CPU Mode (Install onnxruntime-gpu / directml for GPU)", ["CPUExecutionProvider"]


def _estimate_5pt_from_box(frame_bgr: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Estimate 5 facial landmarks inside a face box (refined with eye detector when available)."""
    eyes = []
    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
        roi_gray = cv2.cvtColor(frame_bgr[y : y + int(h * 0.62), x : x + w], cv2.COLOR_BGR2GRAY)
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=4, minSize=(int(w * 0.12), int(h * 0.10)))

    left_eye = np.array([x + w * 0.32, y + h * 0.38], dtype=np.float32)
    right_eye = np.array([x + w * 0.68, y + h * 0.38], dtype=np.float32)
    if len(eyes) >= 2:
        top2 = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
        top2.sort(key=lambda e: e[0])
        left_eye = np.array([x + top2[0][0] + top2[0][2] * 0.5, y + top2[0][1] + top2[0][3] * 0.5], dtype=np.float32)
        right_eye = np.array([x + top2[1][0] + top2[1][2] * 0.5, y + top2[1][1] + top2[1][3] * 0.5], dtype=np.float32)

    nose = np.array([x + w * 0.50, y + h * 0.57], dtype=np.float32)
    left_mouth = np.array([x + w * 0.36, y + h * 0.76], dtype=np.float32)
    right_mouth = np.array([x + w * 0.64, y + h * 0.76], dtype=np.float32)
    return np.vstack([left_eye, right_eye, nose, left_mouth, right_mouth]).astype(np.float32)


def _match_lab_color(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Reinhard LAB mean/std color transfer inside `mask > 0` so swapped skin matches target lighting."""
    m = mask > 32
    if np.count_nonzero(m) < 40:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        s_vals = src_lab[:, :, ch][m]
        r_vals = ref_lab[:, :, ch][m]
        s_mean, s_std = float(np.mean(s_vals)), max(float(np.std(s_vals)), 1.0)
        r_mean, r_std = float(np.mean(r_vals)), max(float(np.std(r_vals)), 1.0)
        # Blend 80% of target std to avoid harsh contrast artifacts
        scale = 0.8 * (r_std / s_std) + 0.2
        adjusted = (src_lab[:, :, ch] - s_mean) * scale + r_mean
        out_lab[:, :, ch] = np.clip(adjusted, 0, 255)

    return cv2.cvtColor(out_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


class HypocriteFaceEngine:
    """Production face-swap processor supporting both photos and video streams."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.hw_label, self.providers = detect_hardware_provider()

        self._yunet = None
        self._arcface_sess = None
        self._swapper_sess = None
        self._emap: Optional[np.ndarray] = None

    def neural_models_ready(self) -> bool:
        return all((self.models_dir / name).is_file() for name in MODEL_URLS)

    def ensure_yunet(self) -> Optional[Path]:
        """Auto-download tiny 230 KB OpenCV YuNet 5-pt detector if internet is reachable."""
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
        """Download YuNet + ArcFace + inswapper_128 ONNX models once into `models/`."""
        downloaded = []
        for fname, urls in MODEL_URLS.items():
            dest = self.models_dir / fname
            if dest.is_file() and dest.stat().st_size > 50_000:
                downloaded.append(f"{fname} (already cached)")
                continue
            if progress_cb:
                progress_cb(f"Downloading {fname}...")
            tmp = dest.with_suffix(".part")
            last_err: Optional[Exception] = None
            for url in urls:
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as out:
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

    def detect_face(self, frame_bgr: np.ndarray) -> Optional[DetectedFace]:
        """Detect the primary face and its 5 keypoints using YuNet ONNX (or Haar fallback)."""
        h, w = frame_bgr.shape[:2]
        yunet_path = self.ensure_yunet()
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            try:
                detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.55, 0.3, 5000)
                _, faces = detector.detect(frame_bgr)
                if faces is not None and len(faces) > 0:
                    best = max(faces, key=lambda f: float(f[2] * f[3]))
                    x, y, bw, bh = [int(round(v)) for v in best[:4]]
                    kps = best[4:14].reshape(5, 2).astype(np.float32)
                    return DetectedFace(bbox=(x, y, bw, bh), kps=kps, score=float(best[14]))
            except Exception:
                pass

        # Fallback to built-in OpenCV Haar cascade when available in OpenCV 4.x
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(42, 42))
            if len(boxes) > 0:
                x, y, bw, bh = [int(v) for v in max(boxes, key=lambda b: b[2] * b[3])]
                kps = _estimate_5pt_from_box(frame_bgr, x, y, bw, bh)
                return DetectedFace(bbox=(x, y, bw, bh), kps=kps, score=0.85)
        return None

    # ---------- Neural ONNX inswapper_128 pipeline ----------
    def _load_neural_sessions(self) -> None:
        if self._arcface_sess is not None and self._swapper_sess is not None:
            return
        import onnx
        from onnx import numpy_helper
        import onnxruntime as ort

        arc_path = self.models_dir / "w600k_r50.onnx"
        swp_path = self.models_dir / "inswapper_128.onnx"
        self._arcface_sess = ort.InferenceSession(str(arc_path), providers=self.providers)
        self._swapper_sess = ort.InferenceSession(str(swp_path), providers=self.providers)

        model_proto = onnx.load(str(swp_path))
        self._emap = numpy_helper.to_array(model_proto.graph.initializer[-1])

    def _extract_identity_latent(self, face_img_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        M, _ = cv2.estimateAffinePartial2D(face.kps, ARCFACE_DST_112, method=cv2.LMEDS)
        aligned = cv2.warpAffine(face_img_bgr, M, (112, 112), borderValue=0.0)
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb / 127.5) - 1.0).transpose(2, 0, 1)[None, ...]
        inp_name = self._arcface_sess.get_inputs()[0].name
        emb = self._arcface_sess.run(None, {inp_name: blob})[0].reshape(1, -1)
        emb = emb / max(float(np.linalg.norm(emb)), 1e-8)
        latent = np.dot(emb, self._emap)
        latent = latent / max(float(np.linalg.norm(latent)), 1e-8)
        return latent.astype(np.float32)

    def _swap_frame_neural(self, target_frame_bgr: np.ndarray, dst_face: DetectedFace, src_latent: np.ndarray) -> np.ndarray:
        # Official InsightFace 128x128 alignment: 112x112 ArcFace template shifted +8px horizontally
        dst_128 = ARCFACE_DST_112.copy()
        dst_128[:, 0] += 8.0
        M, _ = cv2.estimateAffinePartial2D(dst_face.kps, dst_128, method=cv2.LMEDS)
        if M is None:
            return target_frame_bgr
        crop = cv2.warpAffine(target_frame_bgr, M, (128, 128), flags=cv2.INTER_LINEAR, borderValue=0.0)

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = rgb.transpose(2, 0, 1)[None, ...]
        inputs = self._swapper_sess.get_inputs()
        img_in = next(i.name for i in inputs if len(i.shape) == 4)
        lat_in = next(i.name for i in inputs if len(i.shape) == 2)
        pred = self._swapper_sess.run(None, {img_in: blob, lat_in: src_latent})[0][0]
        swapped_128 = cv2.cvtColor((np.clip(pred.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        mask_128 = np.zeros((128, 128), dtype=np.uint8)
        cv2.ellipse(mask_128, (64, 66), (48, 54), 0, 0, 360, 255, -1)
        swapped_128 = _match_lab_color(swapped_128, crop, mask_128)

        # Mild high-frequency detail enhancement before upsampling to high-res target frame
        blur_128 = cv2.GaussianBlur(swapped_128, (0, 0), 1.0)
        swapped_128 = cv2.addWeighted(swapped_128, 1.22, blur_128, -0.22, 0)

        IM = cv2.invertAffineTransform(M)
        h, w = target_frame_bgr.shape[:2]
        warped_face = cv2.warpAffine(swapped_128, IM, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        warped_raw_mask = cv2.warpAffine(mask_128, IM, (w, h), flags=cv2.INTER_LINEAR)
        face_span = max(24, int(max(dst_face.bbox[2], dst_face.bbox[3])))
        ksize = max(15, (face_span // 7) | 1)
        warped_mask = (cv2.GaussianBlur(warped_raw_mask, (ksize, ksize), 0).astype(np.float32) / 255.0)[..., None]

        blended = warped_face.astype(np.float32) * warped_mask + target_frame_bgr.astype(np.float32) * (1.0 - warped_mask)
        return np.clip(blended, 0, 255).astype(np.uint8)

    # ---------- Instant Seamless Poisson Face-Swap Fallback ----------
    def _swap_frame_poisson(
        self,
        base_frame_bgr: np.ndarray,
        base_face: DetectedFace,
        mask_img_bgr: np.ndarray,
        mask_face: DetectedFace,
    ) -> np.ndarray:
        """Align `mask_face` onto `base_face` using 5-pt similarity + LAB color transfer + Poisson seamlessClone."""
        h, w = base_frame_bgr.shape[:2]
        M, _ = cv2.estimateAffinePartial2D(mask_face.kps, base_face.kps, method=cv2.LMEDS)
        if M is None:
            return base_frame_bgr

        warped = cv2.warpAffine(mask_img_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        bx, by, bw, bh = base_face.bbox
        cx = max(1, min(w - 2, int(round(bx + bw * 0.50))))
        cy = max(1, min(h - 2, int(round(by + bh * 0.53))))
        ax_x = max(8, int(round(bw * 0.40)))
        ax_y = max(8, int(round(bh * 0.46)))

        # Keep ellipse strictly inside image bounds for cv2.seamlessClone
        ax_x = min(ax_x, cx - 2, w - cx - 2)
        ax_y = min(ax_y, cy - 2, h - cy - 2)
        if ax_x < 6 or ax_y < 6:
            return base_frame_bgr

        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(poly_mask, (cx, cy), (ax_x, ax_y), 0, 0, 360, 255, -1)

        harmonized = _match_lab_color(warped, base_frame_bgr, poly_mask)
        try:
            cloned = cv2.seamlessClone(harmonized, base_frame_bgr, poly_mask, (cx, cy), cv2.NORMAL_CLONE)
            # Soft feather blend (85% Poisson clone + 15% harmonized) for natural skin texture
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
        """Swap `target_mask_face` onto `source_photo`, apply visible + invisible watermarks, and save PNG."""
        base_img = cv2.imdecode(np.fromfile(str(source_photo_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        mask_img = cv2.imdecode(np.fromfile(str(target_mask_face_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if base_img is None or mask_img is None:
            raise ValueError("Could not decode uploaded photo(s). Please upload a valid PNG/JPG/WEBP image.")

        base_face = self.detect_face(base_img)
        if base_face is None:
            raise ValueError("No clear face detected in Your Performance (Step 1). Please use a clear front-facing photo.")
        mask_face = self.detect_face(mask_img)
        if mask_face is None:
            raise ValueError("No clear face detected in The Mask (Step 2). Please upload a clear front-facing face photo.")

        engine_used = f"Poisson Seamless Landmark Blend ({self.hw_label})"
        if self.neural_models_ready():
            try:
                self._load_neural_sessions()
                latent = self._extract_identity_latent(mask_img, mask_face)
                swapped = self._swap_frame_neural(base_img, base_face, latent)
                engine_used = f"Neural InSwapper-128 ONNX ({self.hw_label})"
            except Exception:
                swapped = self._swap_frame_poisson(base_img, base_face, mask_img, mask_face)
        else:
            swapped = self._swap_frame_poisson(base_img, base_face, mask_img, mask_face)

        # Stamp visible mask logo badge + embed invisible cryptographic LSB signature
        watermarked = stamp_visible_watermark_bgr(swapped)
        watermarked = embed_invisible_watermark_bgr(watermarked, tag="photo-swap")

        out_path = Path(output_png_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", watermarked)
        if not ok:
            raise RuntimeError("Failed to encode output PNG.")
        out_path.write_bytes(encoded.tobytes())
        return out_path, engine_used

    def extract_first_face_frame(self, media_path: str | Path) -> Tuple[np.ndarray, DetectedFace]:
        """Load a face image (or the first clear face frame from a video) for Step 2 target mask."""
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
            raise ValueError("No clear face detected in the uploaded target mask video.")

        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode target mask image.")
        face = self.detect_face(img)
        if face is None:
            raise ValueError("No clear face detected in The Mask (Step 2). Use a clear front-facing portrait.")
        return img, face

    def swap_video_frames(
        self,
        source_video_path: str | Path,
        target_mask_media_path: str | Path,
        raw_video_out_path: str | Path,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        max_frames: int = 450,
    ) -> Tuple[Path, str, float]:
        """Swap face across video frames, stamp visible + invisible watermarks, and return (raw_mp4, engine_used, fps)."""
        mask_img, mask_face = self.extract_first_face_frame(target_mask_media_path)

        use_neural = False
        latent = None
        engine_used = f"Poisson Seamless Landmark Blend ({self.hw_label})"
        if self.neural_models_ready():
            try:
                self._load_neural_sessions()
                latent = self._extract_identity_latent(mask_img, mask_face)
                use_neural = True
                engine_used = f"Neural InSwapper-128 ONNX ({self.hw_label})"
            except Exception:
                use_neural = False

        cap = cv2.VideoCapture(str(source_video_path))
        if not cap.isOpened():
            raise ValueError("Could not open source video.")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 120.0:
            fps = 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        total = min(max_frames, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or max_frames))

        out_path = Path(raw_video_out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        idx = 0
        last_face: Optional[DetectedFace] = None
        try:
            while idx < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                face = self.detect_face(frame)
                if face is not None:
                    last_face = face
                active_face = face or last_face

                if active_face is not None:
                    if use_neural and latent is not None:
                        frame = self._swap_frame_neural(frame, active_face, latent)
                    else:
                        frame = self._swap_frame_poisson(frame, active_face, mask_img, mask_face)

                frame = stamp_visible_watermark_bgr(frame)
                if idx == 0:
                    frame = embed_invisible_watermark_bgr(frame, tag="video-swap")
                writer.write(frame)
                idx += 1
                if progress_cb and total > 0:
                    progress_cb(idx, total)
        finally:
            cap.release()
            writer.release()

        if idx == 0:
            raise ValueError("Source video contained 0 readable frames.")
        return out_path, engine_used, fps
