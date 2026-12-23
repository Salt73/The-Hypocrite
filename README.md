<div align="center">
  <img src="static/banner.svg" width="100%" alt="The Hypocrite — Local Neural Identity & Forensic Studio">
  <br><br>
  <p>
    <a href="https://github.com/Salt73/The-Hypocrite/actions"><img src="https://github.com/Salt73/The-Hypocrite/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
    <img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-C99B45?labelColor=0b0b0f" alt="Python 3.10-3.13">
    <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%7C%20AMD%20%26%20NVIDIA%20DirectML-C99B45?labelColor=0b0b0f" alt="GPU Acceleration">
    <img src="https://img.shields.io/badge/execution-100%25%20Local%20%26%20Offline--Capable-1a1920?labelColor=0b0b0f" alt="Local Execution">
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-26262e?labelColor=0b0b0f" alt="CC BY-NC-SA 4.0"></a>
  </p>
</div>

> *“The crowd believes what it sees and trusts what it hears. **The Hypocrite** commands both—wearing another’s likeness in high definition, speaking in borrowed timber, yet leaving an indelible cryptographic mark that only its own eye can expose.”*

---

## Table of Contents

1. [What Is The Hypocrite?](#1-what-is-the-hypocrite)
2. [Core Capabilities (The Three Acts)](#2-core-capabilities-the-three-acts)
3. [How It Works Under the Hood (Full Architecture)](#3-how-it-works-under-the-hood-full-architecture)
4. [Hardware & GPU Acceleration (NVIDIA, AMD & CPU)](#4-hardware--gpu-acceleration-nvidia-amd--cpu)
5. [Dependencies & Neural Model Weights Explained](#5-dependencies--neural-model-weights-explained)
6. [Installation & Setup Guide](#6-installation--setup-guide)
7. [Using on Both PC and Mobile Phone (Wi-Fi Studio)](#7-using-on-both-pc-and-mobile-phone-wi-fi-studio)
8. [Step-by-Step Operating Manual](#8-step-by-step-operating-manual)
9. [Online vs. Offline Operation](#9-online-vs-offline-operation)
10. [REST API Reference](#10-rest-api-reference)
11. [Repository Structure & Automated Testing](#11-repository-structure--automated-testing)
12. [Troubleshooting](#12-troubleshooting)
13. [Responsible Use & License](#13-responsible-use--license)

---

## 1. What Is The Hypocrite?

**The Hypocrite** is a self-hosted, GPU-accelerated **Face Replacement, Voice Timbre Transfer, and Deepfake Forensic Verification Studio** designed for desktop browsers and mobile phones over local Wi-Fi.

Unlike fragile scripts that output blurry `128×128` cutouts or vibrating video overlays, The Hypocrite runs a **6-model neural vision pipeline** paired with **two-pass sub-pixel optical-flow skull stabilization**, **512×512 generative facial restoration**, **acoustic vocal pitch/formant transfer**, and **cryptographic provenance watermarking**. Every computation executes **locally on your own machine**—no photos, videos, or voice recordings are ever transmitted to external servers.

---

## 2. Core Capabilities (The Three Acts)

### Act I — `Impersonate` (Face & Voice Synthesis)
- **High-Definition Photo Synthesis:** Capture a `1080p` portrait straight from your PC webcam or phone camera—or upload an existing image—and project a target person's facial identity onto it with neural hair/beard/glasses occlusion protection, 3D directional room-lighting transfer, and `512×512` `GFPGANv1.4` detail restoration.
- **Zero-Jitter Video Synthesis:** Record or upload a moving video performance. A two-pass bidirectional Lucas-Kanade optical-flow and rigid-cranium Umeyama SVD trajectory solver locks the synthesized identity to your upper skull with **0.0 ms lag** and **zero frame-to-frame filter vibration** while you turn your head, speak, or laugh.
- **Borrowed Voice Transfer (Optional for Video):** Provide a 5–20 second audio or video sample of the target speaker. The acoustic engine extracts fundamental vocal pitch (`F0`) and 1024-bin STFT spectral timbre envelopes to reshape your recorded speech into the target's vocal register, muxed into browser-native H.264 + AAC `.mp4`.

### Act II — `The Mark` (Dual Provenance Watermarking)
- **Visible Obsidian-Gold Crest:** Every generated `.png` and `.mp4` frame is automatically stamped in the bottom-right corner with The Hypocrite's minimalist circular gold emblem (`THE HYPOCRITE`).
- **Invisible Cryptographic Signature:** Embeds a deterministic blue-channel Least-Significant-Bit (LSB) steganographic payload (`HYPOCRITE_AI_V1|<UTC_ISO8601>|<SHA256_16>`) into generated images/keyframes and injects `comment=HYPOCRITE_AI_V1|synthetic-watermarked` into H.264 MP4 container headers.

### Act III — `Unmask` (Forensic Deepfake Detector)
- Inspects any suspicious photo or video across **four independent forensic layers**:
  1. Invisible steganographic LSB signature extraction.
  2. MP4/container provenance header inspection & visible emblem detection.
  3. Inner-vs-outer Laplacian high-frequency skin texture variance, Sobel jawline/cheek perimeter seam gradients, and LAB chrominance divergence.
  4. Frame-to-frame temporal luminance jitter analysis on video streams.
- Produces a `0–100%` **Synthetic Probability** score (`LIKELY AUTHENTIC`, `SUSPICIOUS ARTIFACTS`, or `SYNTHETIC / MASK DETECTED`) with itemized forensic clues.

---

## 3. How It Works Under the Hood (Full Architecture)

```mermaid
flowchart TD
    subgraph Client["Desktop & Mobile Web Studio (0.0.0.0:8765)"]
        UI["Matte-Black & Brushed-Gold UI (static/index.html)"]
        CAM["1080p Live Camera / MediaRecorder / File Drop"]
    end

    subgraph Server["FastAPI Asynchronous Studio Server (app.py)"]
        IMP["POST /api/impersonate (Consent Gate & Async Job Queue)"]
        UNM["POST /api/unmask (Forensic Verification Endpoint)"]
    end

    subgraph Vision["6-Model Neural Vision & Stabilization Engine (face_engine.py)"]
        DET["1. Soft-NMS SCRFD RetinaFace-10G (or Bundled YuNet Fallback)"]
        OPT["2. Video Pass 1: Bidirectional LK Optical Flow + Rigid-Cranium Umeyama SVD"]
        SWP["3. ArcFace w600k_r50 (512-D Latent) + InSwapper-128 Synthesis"]
        MSK["4. Continuous Softmax BiSeNet (19-Class) + DFL XSeg Neural Occluder"]
        LIT["5. Skin-Only Reinhard LAB Match + 3D Directional Room-Shading Transfer"]
        GFP["6. GFPGANv1.4 512x512 HD Restoration + 3-Level Laplacian Pyramid Blend"]
    end

    subgraph Audio["Acoustic & Container Engine (voice_engine.py)"]
        VCE["YIN F0 Pitch Shift + STFT Spectral Timbre Envelope + H.264/AAC FFmpeg Mux"]
    end

    subgraph Safety["Provenance & Forensics (watermark.py / unmask_engine.py)"]
        WMK["Visible Gold Emblem Stamp + Steganographic Blue-Channel LSB Signature"]
        FOR["4-Layer Forensic Scanner (LSB + Container + Boundary/Texture + Flicker)"]
    end

    CAM --> UI --> IMP
    UI --> UNM
    IMP --> DET --> OPT --> SWP --> MSK --> LIT --> GFP --> WMK
    IMP --> VCE --> WMK
    UNM --> FOR
```

### Key Engineering Innovations in `face_engine.py`

1. **Soft-NMS Sub-Pixel Anchor Fusion (`_detect_retinaface`)**
   Standard SCRFD detectors pick a single winning grid anchor (`argmax`), causing keypoints to snap between `8px` and `16px` grid cells across video frames. The Hypocrite fuses all overlapping confident anchor predictions (`IoU >= 0.42`) weighted by `(score - 0.38)²`, turning RetinaFace-10G into a smooth sub-pixel landmark regressor.
2. **Rigid-Cranium Weighted Umeyama SVD (`weighted_umeyama_2x3`)**
   Standard 5-point `cv2.LMEDS` estimators randomly switch 2-point subsets between frames and give the two moving mouth corners 40% weight—causing the forehead, eyes, and nose to bounce every time you open your mouth to speak. The Hypocrite replaces `LMEDS` with closed-form weighted Umeyama SVD (`[0.36, 0.36, 0.20, 0.04, 0.04]`), locking **92% of head pose** (`x, y, scale, roll`) to the rigid upper skull (`left_eye`, `right_eye`, `nose`) while chaining `M_128 = M_512_TO_128 @ M_512` for **0.000 px drift** between `128×128` and `512×512` spaces.
3. **Two-Pass Zero-Phase Optical-Flow Video Stabilizer (`_solve_smooth_video_poses`)**
   Before rendering video frames, Pass 1 tracks your upper cranium forward and backward across the clip using pyramidal Lucas-Kanade optical flow (`cv2.calcOpticalFlowPyrLK`), decomposes pose into physical degrees of freedom `(cx, cy, log_scale, cos_roll, sin_roll)`, and applies zero-phase Gaussian trajectory filtering (`0.0 ms` phase lag; reduces frame-to-frame scale jitter by **>7×**).
4. **Continuous Softmax BiSeNet + DFL XSeg + 3D Directional Room Shading**
   Instead of hard binary `argmax` masks (which flicker along hairlines and beards), class probabilities are evaluated via continuous 19-class softmax, protecting eyeglasses (`class 6`), hats (`class 18`), and overhanging forehead hair curls (`class 17`), then blended via a **3-level Burt-Adelson Laplacian pyramid** with low-frequency 3D room illumination matching (`_transfer_directional_shading_512`).
5. **Webcam Chroma Cleanup & Motion-Adaptive `512×512` Temporal Deflicker**
   Low-resolution (`< 960p`) webcam photos undergo `YCrCb` bilateral chrominance denoising (removing purple/green sensor blotches while preserving luminance hair sharpness) and cubic HD upscaling prior to `GFPGANv1.4` `512×512` restoration. On video, canonical `512×512` motion-adaptive temporal filtering stabilizes static skin micro-texture while keeping fast lip movements and eye blinks sharp.

---

## 4. Hardware & GPU Acceleration (NVIDIA, AMD & CPU)

The Hypocrite explicitly supports **both NVIDIA and AMD graphics cards**, with automatic CPU fallback when no discrete GPU is installed:

| GPU / Hardware | Operating System | ONNX Execution Provider | Python Package | How It Is Configured |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA GeForce / RTX** *(e.g. GTX 10-series through RTX 40/50-series)* | Windows 10 / 11 | `DmlExecutionProvider` (DirectX 12 DirectML) | `onnxruntime-directml` | **Installed automatically** by `requirements.txt` & `Start_The_Hypocrite.bat` (zero CUDA Toolkit install required) |
| **AMD Radeon RX / Vega / RDNA** | Windows 10 / 11 | `DmlExecutionProvider` (DirectX 12 DirectML) | `onnxruntime-directml` | **Installed automatically** by `requirements.txt` & `Start_The_Hypocrite.bat` |
| **NVIDIA CUDA** *(Optional Native CUDA 12)* | Windows / Linux | `CUDAExecutionProvider` | `onnxruntime-gpu` | Run: `pip uninstall -y onnxruntime onnxruntime-directml && pip install onnxruntime-gpu` |
| **Multi-Core CPU Fallback** | Windows / Linux / macOS | `CPUExecutionProvider` | `onnxruntime` | **Automatic fallback** when no CUDA or DirectML device is present |

When the server starts, the top bar displays your active hardware (for example, `Hardware: NVIDIA GeForce GTX 1080` or `AMD Radeon RX ...`) and neural engine readiness.

---

## 5. Dependencies & Neural Model Weights Explained

Every Python dependency in [`requirements.txt`](requirements.txt) uses prebuilt binary wheels—**no C++ compiler, Visual Studio Build Tools, or system-wide FFmpeg installation is required**.

### Python Package Dependencies

| Package | Version | Exact Role in The Hypocrite |
| :--- | :--- | :--- |
| `fastapi` | `>=0.110.0` | High-performance async REST API, job polling endpoints, and static studio server |
| `uvicorn` | `>=0.29.0` | ASGI HTTP server binding `0.0.0.0:8765` for simultaneous PC and Wi-Fi phone access |
| `python-multipart` | `>=0.0.9` | Multipart form-data streaming for photo, video, and voice uploads |
| `opencv-python` | `>=4.9.0` | Image/video decoding, pyramidal LK optical flow, LAB/YCrCb color math, Laplacian pyramids, and YuNet |
| `Pillow` | `>=10.2.0` | Anti-aliased RGBA compositing and typography for the visible circular gold emblem watermark |
| `numpy` | `>=1.24.0` | Weighted Umeyama SVD matrix algebra, softmax tensor operations, and blue-channel LSB steganography |
| `scipy` | `>=1.11.0` | Zero-phase 1D Gaussian trajectory filtering (`gaussian_filter1d`) and spectral envelope smoothing |
| `onnx` | `>=1.15.0` | Reads the `emap` 512×512 identity projection matrix embedded inside `inswapper_128.onnx` |
| `onnxruntime-directml` | `>=1.17.0` *(Win32)* | Hardware-accelerated ONNX inference across **NVIDIA and AMD GPUs** on Windows via DirectML |
| `onnxruntime` | `>=1.17.0` *(Non-Win32)* | Cross-platform ONNX inference on Linux/macOS and GitHub Actions CI runners |
| `librosa` | `>=0.10.1` | YIN vocal pitch (`F0`) tracking, semitone pitch shifting, and 1024-bin STFT/ISTFT timbre matching |
| `soundfile` | `>=0.12.1` | Lossless 22.05 kHz floating-point WAV reading and synthesis |
| `SpeechRecognition` | `>=3.10.0` | Optional spoken consent phrase check on uploaded voice reference clips |
| `imageio-ffmpeg` | `>=0.4.9` | Self-contained bundled `ffmpeg` binary for audio extraction and H.264 + AAC faststart `.mp4` encoding |
| `pytest` & `httpx` | `>=8.0.0` / `>=0.27.0` | Automated end-to-end unit, forensic, and FastAPI `TestClient` verification suite |

### Neural ONNX Weights (`models/`)

| Model File | Size | Bundled in Git? | Role in the Pipeline |
| :--- | :--- | :--- | :--- |
| `yunet.onnx` | `0.23 MB` | **Yes** (works 100% offline immediately) | Fast 5-point detector powering instant zero-download offline fallback & Unmask face isolation |
| `retinaface_10g.onnx` | `16.1 MB` | Auto-downloaded once | SCRFD 10G sub-pixel 5-point detector matching official `buffalo_l` landmark geometry |
| `w600k_r50.onnx` | `166.0 MB` | Auto-downloaded once | ArcFace ResNet-50 extracting 512-D L2-normalized facial identity embeddings |
| `inswapper_128.onnx` | `528.5 MB` | Auto-downloaded once | Core latent-conditioned neural face replacement generator |
| `face_occluder.onnx` | `67.1 MB` | Auto-downloaded once | DFL XSeg `256×256` neural occlusion mask preserving hair, hands, microphones, and contours |
| `face_parser.onnx` | `50.7 MB` | Auto-downloaded once | BiSeNet `512×512` 19-class semantic face parser separating skin, eyes, brows, lips, hair, and glasses |
| `gfpgan_1.4.onnx` | `324.5 MB` | Auto-downloaded once | GFPGAN v1.4 `512×512` generative facial prior restoring crisp eyes, eyelashes, and skin micro-texture |

*(Clicking **Download Neural Weights** in the top bar downloads and caches all weights into `models/` automatically with live progress.)*

---

## 6. Installation & Setup Guide

### Prerequisites
- **Operating System:** Windows 10/11 (64-bit), Linux, or macOS.
- **Python:** **Python 3.10, 3.11, 3.12, or 3.13** ([Download Python](https://www.python.org/downloads/) — on Windows, tick **"Add python.exe to PATH"** during installation).
- **Recommended Hardware:** Any NVIDIA GeForce/RTX or AMD Radeon GPU with `>= 4 GB VRAM` (also runs on CPU).

---

### Option A — Windows 1-Click Launcher (Recommended for Everyone)

1. Download or clone this repository:
   ```bash
   git clone https://github.com/Salt73/The-Hypocrite.git
   cd The-Hypocrite
   ```
   *(Or click **Code → Download ZIP** on GitHub and extract the folder anywhere on your PC.)*
2. Double-click **`Start_The_Hypocrite.bat`**.
3. On your very first launch, the launcher automatically:
   - Creates an isolated `venv/` Python virtual environment.
   - Installs every dependency in `requirements.txt` (including NVIDIA + AMD DirectML GPU acceleration).
   - Starts the studio server on port `8765` and opens **`http://localhost:8765`** in your default browser.
4. Click **Download Neural Weights** once in the top bar (if not already cached) until the badge turns green (`✓ Neural Engine Ready`).

---

### Option B — Manual Terminal Setup (Windows / Linux / macOS)

```bash
git clone https://github.com/Salt73/The-Hypocrite.git
cd The-Hypocrite

# 1. Create and activate an isolated virtual environment
python -m venv venv

# Windows PowerShell / CMD:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

# 2. Install all dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# (Optional on Linux with NVIDIA CUDA 12 GPU):
# pip uninstall -y onnxruntime && pip install onnxruntime-gpu

# 3. Launch the Web Studio on all interfaces (PC + Wi-Fi LAN)
python -m uvicorn app:app --host 0.0.0.0 --port 8765
```

Open **`http://localhost:8765`** in Chrome, Edge, Brave, Firefox, or Safari.

---

## 7. Using on Both PC and Mobile Phone (Wi-Fi Studio)

The Hypocrite is engineered so your **phone acts as a wireless handheld camera and control surface** while your **PC's NVIDIA or AMD GPU executes the heavy neural synthesis**:

1. Ensure your PC and your smartphone (iPhone or Android) are connected to the **same Wi-Fi network**.
2. On the PC interface, click **Mobile Wi-Fi** in the top-right bar to display your PC's LAN URL (for example, `http://192.168.1.3:8765`).
3. Open that exact URL in **Safari (iOS)** or **Chrome (Android)**.
   - *Firewall tip (Windows):* If your phone cannot reach the address on first try, allow `python.exe` through **Windows Defender Firewall (Private Networks)** for TCP port `8765`.
   - *Mobile camera tip:* Mobile browsers restrict live `getUserMedia` video streams on non-HTTPS LAN addresses; on your phone, tap **Browse File → Take Photo or Video** to capture full-resolution native iOS/Android camera footage directly into Step 1 or Step 2.

---

## 8. Step-by-Step Operating Manual

### Mode 1: `Impersonate` (Photo or Video + Voice)
1. **Select Media Format:** Choose **Photo** or **Video + Voice** at the top of the left panel.
2. **Step 1 → Source Performance:** Drag and drop your photo or video, or click **Use Camera** to capture a `1080p` photo or `6 Mbps` live video directly in the browser.
3. **Step 2 → Target Face:** Upload (or capture) a clear, front-facing, well-lit image or video of the person whose face will be applied.
4. **Step 3 → Voice Reference *(Optional, Video Mode)*:** Upload a 5–20 second clean speech clip (`.wav`, `.mp3`, `.m4a`, `.mp4`) of the target person speaking. Leave empty to keep your original video audio.
5. **Confirm Permission & Synthesize:** Tick the permission checkbox and click **Generate Output**. Watch the 4-stage pipeline bar (`1. Landmarks → 2. Face Synthesis → 3. Voice Match → 4. Watermark`).
6. **Export or Verify:** Click **Download Output** to save the watermarked `.png` / `.mp4`, or click **Verify in Unmask** to test it immediately against the forensic detector.

### Mode 2: `Unmask Detector` (Forensic Media Inspection)
1. Switch the top segmented bar to **Unmask Detector**.
2. Drop any image or video into Step 1 (or capture one via camera).
3. Click **Analyze Media** to view the verdict (`LIKELY AUTHENTIC`, `SUSPICIOUS ARTIFACTS`, or `SYNTHETIC / MASK DETECTED`), the `0–100%` probability gauge, and every triggered cryptographic or spatial/temporal forensic indicator.

---

## 9. Online vs. Offline Operation

| Capability | Internet Required? | How It Behaves Offline |
| :--- | :--- | :--- |
| **Neural HD Photo & Video Face Swap** | **No** *(after 1-time weight download)* | Runs 100% locally on your GPU/CPU once `models/*.onnx` are cached |
| **Zero-Download Fallback Face Swap** | **No** *(works immediately out-of-the-box)* | Uses git-bundled `models/yunet.onnx` + Reinhard LAB + OpenCV Poisson `seamlessClone` even if `models/` has never connected to the internet |
| **Voice Pitch (`F0`) & Spectral Timbre Transfer** | **No** | `librosa`, `scipy`, and bundled `imageio-ffmpeg` run 100% offline |
| **Dual Watermarking & `Unmask` Forensics** | **No** | LSB steganography, visible badge stamping, and 4-layer forensics run 100% offline |

---

## 10. REST API Reference

Because the backend is a clean FastAPI service, you can also automate or integrate it programmatically:

| Method & Route | Request Payload | Response |
| :--- | :--- | :--- |
| `GET /api/status` | None | `{ "gpu": "...", "provider": "...", "neural_ready": true, "lan_url": "http://..." }` |
| `POST /api/models/download` | None | `{ "job_id": "mdl_..." }` — asynchronously caches all ONNX weights into `models/` |
| `POST /api/impersonate` | `multipart/form-data`: `source_file`, `mask_file`, optional `voice_file`, `consent_confirmed=true` | `{ "job_id": "job_..." }` |
| `GET /api/jobs/{job_id}` | Path parameter `job_id` | Live progress (`0..100`), `state` (`running` \| `done` \| `error`), `output_url`, `engine_used`, `voice_note` |
| `POST /api/unmask` | `multipart/form-data`: `suspect_file` | `{ "verdict": "...", "fake_probability": 97, "hypocrite_watermark": "...", "clues": [...] }` |
| `GET /outputs/{filename}` | Optional query `?download=true` | Streams generated `.png` or `.mp4` |

---

## 11. Repository Structure & Automated Testing

```text
The-Hypocrite/
├── .github/workflows/ci.yml   # GitHub Actions CI matrix across Python 3.10, 3.11, 3.12 & 3.13
├── app.py                     # FastAPI application, async job manager & static studio mount
├── face_engine.py             # 6-model HD synthesis, Weighted Umeyama SVD & Optical-Flow video stabilizer
├── voice_engine.py            # YIN F0 pitch + STFT timbre voice transfer & H.264/AAC FFmpeg muxer
├── watermark.py               # Visible obsidian-gold emblem & blue-channel LSB steganography
├── unmask_engine.py           # 4-layer forensic deepfake & watermark verification engine
├── models/
│   └── yunet.onnx             # Bundled 227 KB 5-pt detector (other ONNX weights cached here on demand)
├── static/
│   ├── index.html             # Responsive matte-black & brushed-gold desktop/mobile Web Studio
│   ├── banner.svg             # Dark villain theatrical repository header banner
│   ├── logo.png               # Circular metallic-gold dual-mask emblem
│   └── favicon.png            # Studio browser icon
├── tests/
│   ├── fixtures/              # Public-domain portrait fixtures (face_a.jpg, face_b.jpg)
│   └── test_hypocrite.py      # End-to-end pytest suite (watermarks, photo/video swap, voice, API, Unmask)
├── Start_The_Hypocrite.bat    # Windows 1-click virtual environment setup & studio launcher
├── requirements.txt           # Prebuilt cross-platform Python dependencies
└── LICENSE                    # Creative Commons CC BY-NC-SA 4.0 (Non-Commercial)
```

### Running the Automated Test Suite

```bash
pytest -v tests/test_hypocrite.py
```

---

## 12. Troubleshooting

- **`No clear face detected in Step 1 / Step 2`:** Ensure the subject's face is front-facing (not an extreme side profile), unobstructed by dark sunglasses or heavy glare, and at least `80×80` pixels in size.
- **GPU shows `CPU Mode` on Windows with an NVIDIA or AMD card:** Activate `venv` and verify `onnxruntime-directml` is installed (`pip uninstall -y onnxruntime && pip install onnxruntime-directml`), and ensure your Windows graphics driver supports DirectX 12.
- **Port `8765` is already in use:** Close any previous terminal window running `Start_The_Hypocrite.bat`, or launch on another port via `uvicorn app:app --host 0.0.0.0 --port 8766`.

---

## 13. Responsible Use & License

- **Consent & Transparency:** **The Hypocrite** is built strictly for consent-based creative media, filmmaking, visual effects prototyping, accessibility, and forensic deepfake education. Never use this software to impersonate individuals without their explicit consent, generate non-consensual content, deceive, defame, or bypass biometric security systems. Dual visible and cryptographic provenance watermarks are enforced by default on all outputs.
- **License:** Released under **[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](LICENSE)** — free to use, study, and adapt for personal, academic, and non-commercial use; commercial sale or commercial service deployment is strictly prohibited.
