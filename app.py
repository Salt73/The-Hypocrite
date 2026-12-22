"""FastAPI Server for THE HYPOCRITE — Desktop & Mobile Web Studio.

Serves the theatrical dual-mask Web UI on `0.0.0.0:8765` (so both your PC browser
and your phone over Wi-Fi can record/upload photos & videos, swap faces & voices,
download watermarked PNG/MP4 outputs, and inspect suspicious media in UNMASK mode).
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import uuid
from typing import Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from face_engine import HypocriteFaceEngine
from unmask_engine import inspect_media
from voice_engine import convert_voice_to_target, extract_wav_16k, finalize_mp4_with_audio, verify_spoken_consent

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEMP_ROOT = BASE_DIR / "temp_jobs"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
TEMP_ROOT.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="The Hypocrite — Face & Voice Studio", version="1.0.0")
face_engine = HypocriteFaceEngine()

JOBS_LOCK = threading.Lock()
JOBS: Dict[str, Dict] = {}


def _get_lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _detect_gpu_name() -> str:
    try:
        import subprocess
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController | Select-Object -First 1 -ExpandProperty Name)"],
            timeout=4,
        ).decode("utf-8", errors="ignore").strip()
        if out:
            return out
    except Exception:
        pass
    return face_engine.hw_label


GPU_DISPLAY_NAME = _detect_gpu_name()


def _update_job(job_id: str, **kwargs) -> None:
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)


async def _save_upload(upload: UploadFile, dest_dir: Path, prefix: str) -> Path:
    ext = Path(upload.filename or "").suffix.lower() or ".bin"
    target = dest_dir / f"{prefix}{ext}"
    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{upload.filename}' is empty.")
    target.write_bytes(data)
    return target


@app.get("/api/status")
def api_status():
    return {
        "gpu": GPU_DISPLAY_NAME,
        "provider": face_engine.hw_label,
        "neural_ready": face_engine.neural_models_ready(),
        "lan_url": f"http://{_get_lan_ip()}:8765",
    }


@app.post("/api/models/download")
def api_download_models():
    job_id = f"mdl_{uuid.uuid4().hex[:10]}"
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "state": "running",
            "progress": 5,
            "step": 1,
            "message": "Starting ONNX neural model download...",
            "output_url": None,
            "filename": None,
            "media_kind": None,
            "details": None,
        }

    def _worker():
        try:
            downloaded = face_engine.download_neural_models(
                progress_cb=lambda msg: _update_job(job_id, message=msg, progress=55)
            )
            _update_job(
                job_id,
                state="done",
                progress=100,
                step=4,
                message="Neural InSwapper-128 & ArcFace ONNX models cached and ready!",
                details=", ".join(downloaded),
            )
        except Exception as exc:
            _update_job(job_id, state="error", message=f"Model download failed: {exc}")

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/impersonate")
async def api_impersonate(
    source_file: UploadFile = File(...),
    mask_file: UploadFile = File(...),
    voice_file: Optional[UploadFile] = File(None),
    consent_confirmed: str = Form("false"),
):
    if consent_confirmed.lower() not in {"true", "1", "yes", "on"}:
        raise HTTPException(
            status_code=400,
            detail="Explicit consent confirmation is required before running Impersonate.",
        )

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    job_dir = Path(tempfile.mkdtemp(prefix=f"{job_id}_", dir=str(TEMP_ROOT)))

    src_path = await _save_upload(source_file, job_dir, "source")
    msk_path = await _save_upload(mask_file, job_dir, "mask")
    vce_path = None
    if voice_file is not None and (voice_file.filename or "").strip():
        vce_path = await _save_upload(voice_file, job_dir, "voice")

    is_video = src_path.suffix.lower() in {".mp4", ".mov", ".avi", ".webm", ".mkv"}

    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "state": "running",
            "progress": 10,
            "step": 1,
            "message": "Detecting 5-point facial landmarks...",
            "output_url": None,
            "filename": None,
            "media_kind": "video" if is_video else "image",
            "engine_used": None,
            "voice_note": None,
        }

    def _worker():
        try:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if not is_video:
                _update_job(job_id, step=2, progress=45, message="Swapping face & matching skin lighting...")
                out_name = f"hypocrite_photo_{stamp}_{job_id[-4:]}.png"
                out_path = OUTPUTS_DIR / out_name
                _, eng = face_engine.swap_photo(src_path, msk_path, out_path)
                _update_job(
                    job_id,
                    state="done",
                    step=4,
                    progress=100,
                    engine_used=eng,
                    voice_note="Photo mode (no audio stream)",
                    output_url=f"/outputs/{out_name}",
                    filename=out_name,
                    message=f"Mask applied & watermarked via {eng}",
                )
                return

            # Video mode: optional spoken consent check + voice impersonation
            voice_note = "Original source audio preserved (no target voice clip uploaded)"
            final_audio_path: Optional[Path] = src_path

            if vce_path is not None:
                _update_job(job_id, step=1, progress=18, message="Analyzing voice reference audio...")
                ok_consent, consent_msg = verify_spoken_consent(vce_path, job_dir)
                consent_note = consent_msg if ok_consent else "Explicit user consent confirmed"

                src_wav = job_dir / "source_speech.wav"
                tgt_wav = job_dir / "target_voice.wav"
                out_wav = job_dir / "impersonated_voice.wav"
                if extract_wav_16k(src_path, src_wav) and extract_wav_16k(vce_path, tgt_wav):
                    _update_job(job_id, step=3, progress=32, message="Matching vocal pitch & spectral timbre...")
                    transfer_summary = convert_voice_to_target(src_wav, tgt_wav, out_wav)
                    final_audio_path = out_wav
                    voice_note = f"{consent_note} · {transfer_summary}"
                elif not extract_wav_16k(vce_path, tgt_wav):
                    _update_job(job_id, state="error", message="Uploaded voice reference contains no readable audio track.")
                    return
                else:
                    voice_note = "Source video had no speech track; video synthesized without audio."
                    final_audio_path = None

            _update_job(job_id, step=2, progress=40, message="Swapping face across video frames...")
            raw_mp4 = job_dir / "swapped_raw.mp4"

            def _on_frame(done_f: int, total_f: int):
                pct = 40 + int(45 * (done_f / max(total_f, 1)))
                _update_job(job_id, step=2, progress=min(86, pct), message=f"Swapping video frames ({done_f}/{total_f})...")

            _, eng, _ = face_engine.swap_video_frames(src_path, msk_path, raw_mp4, progress_cb=_on_frame)

            _update_job(job_id, step=4, progress=92, message="Encoding H.264 MP4 & embedding watermark signature...")
            out_name = f"hypocrite_video_{stamp}_{job_id[-4:]}.mp4"
            out_path = OUTPUTS_DIR / out_name
            finalize_mp4_with_audio(raw_mp4, out_path, audio_source_path=final_audio_path)

            _update_job(
                job_id,
                state="done",
                step=4,
                progress=100,
                engine_used=eng,
                voice_note=voice_note,
                output_url=f"/outputs/{out_name}",
                filename=out_name,
                message=f"Video face-swapped & watermarked via {eng}",
            )
        except Exception as exc:
            _update_job(job_id, state="error", message=str(exc))
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        return dict(job)


@app.post("/api/unmask")
async def api_unmask(suspect_file: UploadFile = File(...)):
    tmp_dir = Path(tempfile.mkdtemp(prefix="unmask_", dir=str(TEMP_ROOT)))
    try:
        path = await _save_upload(suspect_file, tmp_dir, "suspect")
        report = inspect_media(path)
        return JSONResponse(asdict(report))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/outputs/{filename}")
def serve_output(filename: str, download: bool = False):
    safe_name = Path(filename).name
    target = OUTPUTS_DIR / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found.")
    media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "image/png"
    if download:
        return FileResponse(target, media_type=media_type, filename=safe_name)
    return FileResponse(target, media_type=media_type)


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
