<div align="center">
  <img src="static/logo.png" width="128" alt="The Hypocrite Logo">
  <h1>THE HYPOCRITE</h1>
  <p><strong>Local GPU Face Replacement, Voice Timbre Transfer &amp; Forensic Verification Studio</strong></p>
  <p>
    <a href="https://github.com/Salt73/The-Hypocrite/actions"><img src="https://github.com/Salt73/The-Hypocrite/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-C89B43" alt="Python 3.10-3.13">
    <img src="https://img.shields.io/badge/GPU-NVIDIA%20%7C%20AMD%20DirectML%20%7C%20CUDA-17171c" alt="GPU Support">
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-26262e" alt="License"></a>
  </p>
</div>

---

## Overview

**The Hypocrite** is a self-hosted desktop and mobile web studio for consent-based face replacement, vocal pitch/timbre transfer, and synthetic media detection. All inference runs locally on your own hardware—no photos, videos, or voice clips are uploaded to external cloud servers.

It provides two core operating modes in a single interface:

1. **Impersonate (Synthesis)**
   - **Photo & Video Face Replacement:** Capture a live photo or video directly from your PC webcam or phone camera (or upload an existing file), then apply a target identity from a single reference portrait or video.
   - **Voice Reference Transfer (Optional for Video):** Supply a 5–20 second audio or video clip of the target speaker to shift your recorded speech's fundamental pitch (`F0`) and STFT spectral timbre envelope toward the reference voice, muxed into browser-compatible H.264 + AAC MP4.
   - **Automatic Dual Watermarking:** Every generated image and video receives both a visible emblem badge (`THE HYPOCRITE`) and an embedded steganographic signature (`HYPOCRITE_AI_V1` in blue-channel LSB / MP4 container metadata).

2. **Unmask (Forensic Detector)**
   - Inspects images and videos across four verification layers: embedded steganographic LSB watermarks, container provenance tags, facial boundary gradient seams + inner/outer Laplacian sharpness ratios + LAB chrominance shifts, and frame-to-frame temporal luminance jitter on videos.
   - Outputs an explainable **0–100% Synthetic Probability** score and itemized forensic findings.

---

## Hardware & GPU Acceleration (NVIDIA & AMD)

The Hypocrite runs on **NVIDIA GPUs**, **AMD Radeon GPUs**, and standard multi-core **CPUs** via ONNX Runtime:

| Hardware | Platform | Package / Execution Provider | Setup |
| :--- | :--- | :--- | :--- |
| **NVIDIA GeForce / RTX** | Windows 10/11 | `onnxruntime-directml` (`DmlExecutionProvider`) | **Installed automatically** by `requirements.txt` |
| **AMD Radeon RX / Vega** | Windows 10/11 | `onnxruntime-directml` (`DmlExecutionProvider`) | **Installed automatically** by `requirements.txt` |
| **NVIDIA CUDA (Optional)** | Windows / Linux | `onnxruntime-gpu` (`CUDAExecutionProvider`) | `pip uninstall -y onnxruntime onnxruntime-directml && pip install onnxruntime-gpu` |
| **CPU Fallback** | Windows / Linux / macOS | `onnxruntime` (`CPUExecutionProvider`) | Automatic fallback when no supported GPU is detected |

> **Note:** Neural synthesis uses three compact ONNX weights (`yunet.onnx`, `w600k_r50.onnx`, and `inswapper_128.onnx`, ~550 MB total) stored locally in `models/`. Click **Download Neural Weights** once in the top bar to cache them; if running completely offline before downloading them, the engine automatically falls back to 5-point landmark similarity alignment with Reinhard LAB skin-tone matching and Poisson (`cv2.seamlessClone`) gradient-domain blending.

---

## Quick Start

### Option A — Windows 1-Click Launch (Recommended)

Double-click **`Start_The_Hypocrite.bat`**.

On first launch, the script automatically:
1. Creates an isolated `venv` virtual environment.
2. Installs all required packages (including DirectML GPU support for NVIDIA and AMD graphics cards).
3. Starts the local studio server and opens **`http://localhost:8765`** in your browser.

### Option B — Manual Command Line (Windows / Linux / macOS)

```bash
git clone https://github.com/Salt73/The-Hypocrite.git
cd The-Hypocrite

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8765
```

Then open **`http://localhost:8765`** in Chrome, Edge, Firefox, or Safari.

---

## Using on Both PC and Mobile Phone

Because the server binds to `0.0.0.0:8765`, your phone can act as a wireless camera and controller while your PC's NVIDIA or AMD GPU performs the heavy synthesis:

1. Connect your phone and PC to the **same Wi-Fi network**.
2. Click **Mobile Wi-Fi** in the top-right corner of the desktop app to view your PC's local network address (for example, `http://192.168.1.3:8765`).
3. Open that URL in Safari (iOS) or Chrome (Android) to upload media from your camera roll or download generated outputs directly to your phone.

*(Tip: Modern mobile browsers restrict live `getUserMedia` camera streaming over plain HTTP on LAN IPs; on mobile over HTTP, tap **Browse File** and choose **Take Photo or Video** from your native iOS/Android picker for full-resolution camera capture.)*

---

## Step-by-Step Usage Guide

### Creating a Face / Voice Output (`Impersonate`)
1. **Choose Mode:** Select **Photo** or **Video + Voice** at the top of the left panel.
2. **Step 1 → Source Performance:** Drop your own photo or video (or click **Use Camera** to snap a photo or record a live clip).
3. **Step 2 → Target Face:** Upload a clear, front-facing photo or video of the identity to apply.
4. **Step 3 → Voice Reference *(Optional, Video)*:** Upload a 5–20 second clear speech sample of the target person to transfer their pitch and spectral timbre onto your video's speech track.
5. **Confirm Permission & Generate:** Ensure the consent declaration is checked and click **Generate Output**, then click **Download Output** to save the watermarked `.png` or `.mp4`.

### Verifying Media (`Unmask Detector`)
1. Switch the top segmented control to **Unmask Detector**.
2. Drop any image or video into Step 1 (or click **Verify in Unmask** right after generating an output).
3. Click **Analyze Media** to inspect the synthetic probability score and forensic breakdown.

---

## Project Structure

```text
The-Hypocrite/
├── app.py                     # FastAPI server, background job queue & static studio host
├── face_engine.py             # YuNet 5-pt detector, ArcFace + InSwapper-128 ONNX & Poisson fallback
├── voice_engine.py            # F0 pitch + STFT timbre transfer, consent check & H.264/AAC MP4 muxing
├── watermark.py               # Visible emblem badge & invisible blue-channel LSB steganography
├── unmask_engine.py           # 4-layer forensic detector for images and videos
├── static/
│   ├── index.html             # Responsive desktop & mobile web studio UI
│   ├── logo.png               # Circular gold dual-mask emblem
│   └── favicon.png            # Browser icon
├── tests/
│   ├── fixtures/              # Public-domain portrait fixtures for automated testing
│   └── test_hypocrite.py      # End-to-end pytest suite (engines + FastAPI routes)
├── Start_The_Hypocrite.bat    # Windows 1-click setup and launcher
├── requirements.txt           # Prebuilt cross-platform Python dependencies
└── LICENSE                    # CC BY-NC-SA 4.0 (Non-Commercial)
```

---

## Running Automated Tests

```bash
pytest -v tests/test_hypocrite.py
```

---

## Responsible Use & License

- **Consent & Provenance Only:** Designed strictly for authorized creative, educational, filmmaking, and forensic research workflows where you hold explicit permission from the depicted person. Do not use this software to deceive, defame, impersonate without consent, or bypass identity checks.
- **License:** Distributed under **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](LICENSE)** — free to use, study, and adapt for personal, academic, and non-commercial purposes; commercial use or resale is prohibited.
