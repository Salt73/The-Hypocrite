"""End-to-end automated tests for The Hypocrite (Face Swap, Voice Transfer, Watermark & Unmask API)."""
from __future__ import annotations

from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

from app import app
from face_engine import HypocriteFaceEngine
from unmask_engine import inspect_media
from voice_engine import convert_voice_to_target, finalize_mp4_with_audio
from watermark import (
    check_visible_badge_region,
    embed_invisible_watermark_bgr,
    extract_invisible_watermark_bgr,
    stamp_visible_watermark_bgr,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FACE_A = FIXTURES_DIR / "face_a.jpg"
FACE_B = FIXTURES_DIR / "face_b.jpg"


def _synth_voiced_wav(path: Path, f0_hz: float, duration_s: float = 1.6, sr: int = 22050) -> Path:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    # Rich harmonic series simulating voiced speech
    sig = (
        0.45 * np.sin(2 * np.pi * f0_hz * t)
        + 0.25 * np.sin(2 * np.pi * (2 * f0_hz) * t)
        + 0.14 * np.sin(2 * np.pi * (3 * f0_hz) * t)
        + 0.07 * np.sin(2 * np.pi * (4 * f0_hz) * t)
    )
    envelope = 0.65 + 0.35 * np.sin(2 * np.pi * 3.0 * t)
    sf.write(str(path), (sig * envelope).astype(np.float32), sr)
    return path


def test_watermark_visible_and_invisible_roundtrip():
    canvas = np.full((360, 520, 3), 68, dtype=np.uint8)
    vis = stamp_visible_watermark_bgr(canvas)
    assert vis.shape == canvas.shape
    assert not np.array_equal(vis, canvas)

    matched, gold_pct = check_visible_badge_region(vis)
    assert matched is True
    assert gold_pct > 0.1

    signed = embed_invisible_watermark_bgr(vis, tag="unit-test")
    payload = extract_invisible_watermark_bgr(signed)
    assert payload is not None
    assert "T" in payload and "|" in payload


def test_face_detection_and_photo_swap(tmp_path: Path):
    engine = HypocriteFaceEngine()
    img_a = cv2.imread(str(FACE_A))
    img_b = cv2.imread(str(FACE_B))
    assert img_a is not None and img_b is not None

    fa = engine.detect_face(img_a)
    fb = engine.detect_face(img_b)
    assert fa is not None and fa.kps.shape == (5, 2)
    assert fb is not None and fb.kps.shape == (5, 2)

    # Also verify Poisson fallback directly regardless of whether neural weights are cached
    poisson_out = engine._swap_frame_poisson(img_a, fa, img_b, fb)
    assert poisson_out.shape == img_a.shape

    out_png = tmp_path / "swapped.png"
    res_path, eng_used = engine.swap_photo(FACE_A, FACE_B, out_png)
    assert res_path.is_file()
    assert res_path.stat().st_size > 10_000
    assert any(k in eng_used for k in ("Neural InSwapper", "Poisson Seamless"))

    decoded = cv2.imread(str(out_png))
    assert extract_invisible_watermark_bgr(decoded) is not None


def test_video_face_swap_voice_transfer_and_unmask(tmp_path: Path):
    engine = HypocriteFaceEngine()

    # Create a 6-frame test source video from FACE_A
    img_a = cv2.imread(str(FACE_A))
    src_mp4 = tmp_path / "src_clip.mp4"
    h, w = img_a.shape[:2]
    writer = cv2.VideoWriter(str(src_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (w, h))
    for _ in range(6):
        writer.write(img_a)
    writer.release()

    # Test pitch & spectral timbre voice conversion (130 Hz -> 220 Hz)
    src_wav = _synth_voiced_wav(tmp_path / "src_voice.wav", f0_hz=130.0)
    tgt_wav = _synth_voiced_wav(tmp_path / "tgt_voice.wav", f0_hz=220.0)
    out_wav = tmp_path / "converted_voice.wav"
    summary = convert_voice_to_target(src_wav, tgt_wav, out_wav)
    assert out_wav.is_file() and out_wav.stat().st_size > 10_000
    assert "Pitch shifted" in summary

    raw_mp4 = tmp_path / "raw_swapped.mp4"
    _, eng_used, fps = engine.swap_video_frames(src_mp4, FACE_B, raw_mp4, max_frames=6)
    assert raw_mp4.is_file()
    assert fps > 0

    final_mp4 = tmp_path / "final_swapped.mp4"
    finalize_mp4_with_audio(raw_mp4, final_mp4, audio_source_path=out_wav)
    assert final_mp4.is_file() and final_mp4.stat().st_size > 5_000

    # Unmask forensic detector must catch generated video watermark / metadata
    vid_report = inspect_media(final_mp4)
    assert vid_report.verdict == "SYNTHETIC / MASK DETECTED"
    assert vid_report.fake_probability >= 85


def test_fastapi_studio_endpoints():
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "The Hypocrite" in home.text
    assert "Prototype preview" not in home.text

    status = client.get("/api/status")
    assert status.status_code == 200
    s_json = status.json()
    assert "gpu" in s_json and "lan_url" in s_json

    # Consent guardrail rejection when consent_confirmed=false
    with FACE_A.open("rb") as fa, FACE_B.open("rb") as fb:
        bad = client.post(
            "/api/impersonate",
            files={"source_file": ("a.jpg", fa, "image/jpeg"), "mask_file": ("b.jpg", fb, "image/jpeg")},
            data={"consent_confirmed": "false"},
        )
    assert bad.status_code == 400

    # Valid photo impersonate job + poll + download + Unmask verification
    with FACE_A.open("rb") as fa, FACE_B.open("rb") as fb:
        resp = client.post(
            "/api/impersonate",
            files={"source_file": ("a.jpg", fa, "image/jpeg"), "mask_file": ("b.jpg", fb, "image/jpeg")},
            data={"consent_confirmed": "true"},
        )
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    job = {}
    for _ in range(60):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] != "running":
            break
        time.sleep(0.25)

    assert job["state"] == "done", job
    dl = client.get(f"{job['output_url']}?download=true")
    assert dl.status_code == 200
    assert len(dl.content) > 10_000

    unmask_res = client.post(
        "/api/unmask",
        files={"suspect_file": (job["filename"], dl.content, "image/png")},
    )
    assert unmask_res.status_code == 200
    rep = unmask_res.json()
    assert rep["verdict"] == "SYNTHETIC / MASK DETECTED"
    assert rep["fake_probability"] >= 90
    assert rep["hypocrite_watermark"] is not None
