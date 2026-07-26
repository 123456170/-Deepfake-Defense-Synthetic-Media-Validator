"""
Deepfake Defense & Synthetic Media Validator
=============================================
An offline, open-source heuristic screening tool for images, video, and audio.

IMPORTANT / HONEST SCOPE STATEMENT
-----------------------------------
This tool performs signal-level forensic HEURISTICS (frequency-domain artifacts,
noise-residual analysis, EXIF/metadata checks, facial temporal-consistency proxies,
blink-rate proxies, spectral/prosodic anomaly detection). It does NOT ship a
pretrained deepfake-classifier neural network (e.g. a trained XceptionNet
deepfake detector) because no such weights can be legally/reliably bundled or
downloaded for free in this environment -- shipping an untrained or randomly
initialized "detector" and presenting its output as a real classification score
would be actively misleading. Every score in this app is a transparent,
inspectable statistical heuristic, not a black-box ML verdict, and the app says
so on every page and in every report.

This is a SCREENING AID, not a certified forensic, legal-evidence, or
court-admissible system. It does not integrate with Zoom/Teams/Webex, PBX
systems, blockchain networks, or any paid cloud API -- all processing is 100%
local using open-source Python libraries.
"""

import io
import os
import time
import json
import hashlib
import tempfile
import datetime as dt

import numpy as np
from PIL import Image, ExifTags
import streamlit as st

# ------------------------------------------------------------------------------------
# cv2 is required for image/video analysis. On some minimal cloud images it can fail
# to import (missing system libs like libGL.so.1) or import in a broken/partial state.
# Guard it so the app still boots and shows a clear diagnostic instead of crashing.
# ------------------------------------------------------------------------------------
CV2_OK = True
CV2_IMPORT_ERROR = None
try:
    import cv2
    # touch the attributes we actually need to catch partial/broken installs early
    _ = cv2.data.haarcascades
    _ = cv2.CascadeClassifier
except Exception as e:
    CV2_OK = False
    CV2_IMPORT_ERROR = f"{type(e).__name__}: {e}"

# ------------------------------------------------------------------------------------
# Optional heavy imports guarded so the app degrades gracefully if something's missing
# ------------------------------------------------------------------------------------
try:
    import librosa
    import librosa.display  # noqa: F401 - needed explicitly for specshow
    LIBROSA_OK = True
except Exception:
    LIBROSA_OK = False

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, PageBreak
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    REPORTLAB_OK = True
except Exception:
    REPORTLAB_OK = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Deepfake Defense & Synthetic Media Validator",
    page_icon="🛡️",
    layout="wide",
)

# ======================================================================================
# SHARED UTILITIES
# ======================================================================================

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def new_ledger_entry(filename, content_hash, analysis_type, summary_verdict, confidence):
    return {
        "timestamp_utc": dt.datetime.utcnow().isoformat() + "Z",
        "filename": filename,
        "sha256": content_hash,
        "analysis_type": analysis_type,
        "verdict": summary_verdict,
        "confidence_pct": round(confidence, 1),
    }


def init_state():
    if "ledger" not in st.session_state:
        st.session_state.ledger = []


def risk_badge(score):
    """score: 0-100, higher = more suspicious."""
    if score >= 66:
        return "🔴 HIGH concern", "high"
    elif score >= 35:
        return "🟡 MODERATE concern", "moderate"
    else:
        return "🟢 LOW concern", "low"


def clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


# ======================================================================================
# IMAGE / DOCUMENT FORENSICS
# ======================================================================================

def error_level_analysis(pil_img, quality=90):
    buf = io.BytesIO()
    rgb = pil_img.convert("RGB")
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)
    a = np.asarray(rgb).astype(np.int16)
    b = np.asarray(resaved).astype(np.int16)
    diff = np.abs(a - b).astype(np.uint8)
    ela_score = float(diff.mean())
    return diff, ela_score


def fft_periodicity_score(gray):
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    mag = np.log(np.abs(fshift) + 1)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)
    mid_ring = (r > min(h, w) * 0.15) & (r < min(h, w) * 0.45)
    energy = mag[mid_ring].mean() if mid_ring.any() else 0.0
    total = mag.mean()
    ratio = float(energy / (total + 1e-6))
    return ratio, mag


def noise_residual_score(gray):
    den = cv2.fastNlMeansDenoising(gray, h=10)
    residual = cv2.absdiff(gray, den)
    return float(residual.std())


def exif_report(pil_img):
    info = {}
    try:
        exif = pil_img.getexif()
        if exif:
            for tag_id, val in exif.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                info[str(tag)] = str(val)
    except Exception:
        pass
    flags = []
    if not info:
        flags.append("No EXIF metadata present (common in AI-generated, screenshotted, or stripped images)")
    software = info.get("Software", "")
    for kw in ["Photoshop", "GIMP", "Midjourney", "Stable Diffusion", "DALL", "Firefly", "DreamStudio"]:
        if kw.lower() in str(software).lower():
            flags.append(f"Editing/generation software tag found in metadata: {software}")
    if "DateTimeOriginal" not in info and "DateTime" in info:
        flags.append("Missing DateTimeOriginal while DateTime is present (possible resave/edit)")
    if "Make" not in info and "Model" not in info:
        flags.append("No camera Make/Model tags (real camera photos usually include these)")
    return info, flags


def analyze_image(pil_img):
    gray = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    diff, ela = error_level_analysis(pil_img)
    fft_ratio, fft_mag = fft_periodicity_score(gray)
    noise = noise_residual_score(gray)
    exif_info, exif_flags = exif_report(pil_img)

    # ---- Transparent, documented heuristic scoring (NOT a trained classifier) ----
    score = 0.0
    reasons = []

    if ela > 25:
        score += 20
        reasons.append(f"Elevated error-level analysis signal ({ela:.1f}) — possible localized recompression/splicing")
    if fft_ratio > 1.05:
        score += 25
        reasons.append(f"Frequency-domain mid-ring energy ratio ({fft_ratio:.3f}) suggests periodic upsampling artifacts (common in GAN/diffusion output)")
    if noise < 2.0:
        score += 20
        reasons.append(f"Very low noise-residual std ({noise:.2f}) — unusually 'clean' texture inconsistent with typical camera sensor noise")
    score += min(20, len(exif_flags) * 7)
    if exif_flags:
        reasons.append(f"{len(exif_flags)} metadata flag(s) raised (see details)")

    score = clamp(score)

    return {
        "ela_score": ela,
        "ela_diff_map": diff,
        "fft_ratio": fft_ratio,
        "fft_magnitude": fft_mag,
        "noise_score": noise,
        "exif_info": exif_info,
        "exif_flags": exif_flags,
        "heuristic_score": score,
        "reasons": reasons,
    }


# ======================================================================================
# VIDEO FORENSICS
# ======================================================================================

if CV2_OK:
    _face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    _eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
else:
    _face_cascade = None
    _eye_cascade = None


def analyze_video(path, max_frames=300, progress_cb=None):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    face_boxes = []
    eye_counts = []
    mean_luma = []
    thumb = None
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret or frame_count >= max_frames:
            break
        frame_count += 1
        if thumb is None:
            thumb = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_luma.append(float(gray.mean()))

        faces = _face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            face_boxes.append((x, y, w, h))
            roi = gray[y:y + h, x:x + w]
            eyes = _eye_cascade.detectMultiScale(roi, 1.1, 8, minSize=(15, 15))
            eye_counts.append(len(eyes))
            if frame_count == 1 or (thumb is not None and frame_count == len(face_boxes)):
                thumb_annot = frame.copy()
                cv2.rectangle(thumb_annot, (x, y), (x + w, y + h), (0, 255, 0), 2)
                thumb = thumb_annot
        else:
            face_boxes.append(None)
            eye_counts.append(None)

        if progress_cb and frame_count % 10 == 0:
            progress_cb(min(0.95, frame_count / max_frames))

    cap.release()

    total_frames = len(face_boxes)
    valid_boxes = [b for b in face_boxes if b is not None]
    detection_rate = len(valid_boxes) / max(1, total_frames)

    jitter_scores = []
    prev = None
    for b in face_boxes:
        if b is not None and prev is not None:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            pcx, pcy = prev[0] + prev[2] / 2, prev[1] + prev[3] / 2
            dist = float(np.hypot(cx - pcx, cy - pcy))
            jitter_scores.append(dist / max(b[2], 1))
        if b is not None:
            prev = b
    jitter_mean = float(np.mean(jitter_scores)) if jitter_scores else 0.0
    jitter_std = float(np.std(jitter_scores)) if jitter_scores else 0.0

    valid_eyes = [e for e in eye_counts if e is not None]
    duration_sec = total_frames / fps if fps else 0
    blink_frames = sum(1 for e in valid_eyes if e == 0)
    blink_rate_per_min = (blink_frames / duration_sec * 60) if duration_sec > 0 else 0.0

    luma_arr = np.array(mean_luma)
    flicker_score = 0.0
    if len(luma_arr) > 8:
        kernel = np.ones(5) / 5
        detr = luma_arr - np.convolve(luma_arr, kernel, mode="same")
        spec = np.abs(np.fft.rfft(detr))
        flicker_score = float(spec[1:].std() / (spec[1:].mean() + 1e-6)) if len(spec) > 1 else 0.0

    metrics = {
        "frames_analyzed": total_frames,
        "fps": fps,
        "duration_sec": duration_sec,
        "face_detection_rate": detection_rate,
        "temporal_jitter_mean": jitter_mean,
        "temporal_jitter_std": jitter_std,
        "blink_rate_per_min": blink_rate_per_min,
        "flicker_score": flicker_score,
        "thumbnail": thumb,
        "luma_trace": luma_arr,
    }

    # ---- Transparent heuristic scoring ----
    score = 0.0
    reasons = []

    if detection_rate < 0.5 and total_frames > 5:
        reasons.append(f"Face detected in only {detection_rate*100:.0f}% of frames — inconclusive result, treat other signals with caution")

    if jitter_std > 0.15:
        score += 25
        reasons.append(f"High variance in frame-to-frame facial position ({jitter_std:.3f}) — possible temporal inconsistency between synthesized frames")

    # Human blink rate baseline: ~12-20/min in relaxed conversation. Far outside this is a soft signal only.
    if valid_eyes and (blink_rate_per_min < 4 or blink_rate_per_min > 40):
        score += 20
        reasons.append(f"Blink-rate proxy ({blink_rate_per_min:.1f}/min) falls outside typical human conversational range (~12-20/min) — note: Haar eye-detection is a noisy proxy, not clinical measurement")

    if flicker_score > 1.5:
        score += 20
        reasons.append(f"Elevated luminance flicker in frequency domain ({flicker_score:.2f}) — possible frame-blending or generation artifact")

    score = clamp(score)
    metrics["heuristic_score"] = score
    metrics["reasons"] = reasons
    return metrics


# ======================================================================================
# AUDIO FORENSICS
# ======================================================================================

def analyze_audio(path, sr_target=16000):
    y, sr = librosa.load(path, sr=sr_target, mono=True)
    duration = len(y) / sr

    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_var = float(mel_db.var())

    flatness = librosa.feature.spectral_flatness(y=y)[0]
    flatness_mean = float(flatness.mean())
    flatness_std = float(flatness.std())

    f0_valid = np.array([])
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"), sr=sr
        )
        if f0 is not None:
            f0_valid = f0[~np.isnan(f0)]
    except Exception:
        pass

    f0_std = float(f0_valid.std()) if len(f0_valid) > 3 else 0.0
    f0_mean = float(f0_valid.mean()) if len(f0_valid) > 3 else 0.0
    f0_jitter = float(np.mean(np.abs(np.diff(f0_valid))) / (f0_mean + 1e-6)) if len(f0_valid) > 3 else 0.0

    zcr = librosa.feature.zero_crossing_rate(y)[0]
    zcr_std = float(zcr.std())

    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    contrast_mean = float(contrast.mean())

    S = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    hf_mask = freqs > (sr / 4)
    hf_ratio = float(S[hf_mask].sum() / (S.sum() + 1e-6))

    metrics = {
        "duration_sec": duration,
        "sample_rate": sr,
        "mel_variance": mel_var,
        "spectral_flatness_mean": flatness_mean,
        "spectral_flatness_std": flatness_std,
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "f0_jitter": f0_jitter,
        "zcr_std": zcr_std,
        "spectral_contrast_mean": contrast_mean,
        "high_freq_energy_ratio": hf_ratio,
        "waveform": y,
        "mel_db": mel_db,
    }

    # ---- Transparent heuristic scoring ----
    score = 0.0
    reasons = []

    if flatness_std < 0.002 and duration > 1.0:
        score += 25
        reasons.append(f"Very low variability in spectral flatness ({flatness_std:.5f}) — unnaturally uniform texture, sometimes seen in vocoder/TTS output")

    if len(f0_valid) > 10 and f0_jitter < 0.01:
        score += 25
        reasons.append(f"Extremely low pitch (f0) jitter ({f0_jitter:.4f}) — real speech usually has more micro-variation in intonation than this")

    if hf_ratio < 0.03 and duration > 1.0:
        score += 20
        reasons.append(f"Low high-frequency energy ratio ({hf_ratio:.3f}) — possible bandwidth limiting typical of some synthesis/vocoder pipelines")

    if len(f0_valid) < 5 and duration > 1.5:
        reasons.append("Could not reliably extract pitch contour — voice may be very quiet, noisy, or non-speech; other signals are less reliable here")

    score = clamp(score)
    metrics["heuristic_score"] = score
    metrics["reasons"] = reasons
    return metrics


# ======================================================================================
# REPORT GENERATION (PDF)
# ======================================================================================

def build_pdf_report(analysis_type, filename, content_hash, metrics, reasons, score, extra_images=None):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=16)
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=8, textColor=colors.grey)

    elems = []
    elems.append(Paragraph("Synthetic Media Analysis Report", title_style))
    elems.append(Paragraph(
        "Generated by Deepfake Defense & Synthetic Media Validator — an open-source, offline heuristic screening tool.",
        small))
    elems.append(Spacer(1, 12))

    elems.append(Paragraph(
        "<b>IMPORTANT:</b> This report presents transparent statistical heuristics computed locally on the "
        "submitted file. It is a screening aid only. It is <b>not</b> a certified forensic determination, "
        "does not constitute a trained-neural-network classification, and is <b>not</b> represented as "
        "court-admissible evidence. Any legal or high-stakes use requires review by a qualified forensic examiner.",
        body))
    elems.append(Spacer(1, 12))

    meta_table_data = [
        ["Filename", filename],
        ["Analysis type", analysis_type],
        ["SHA-256 content hash", content_hash],
        ["Report generated (UTC)", dt.datetime.utcnow().isoformat() + "Z"],
        ["Heuristic concern score", f"{score:.1f} / 100"],
    ]
    t = Table(meta_table_data, colWidths=[1.8 * inch, 4.5 * inch])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    elems.append(t)
    elems.append(Spacer(1, 16))

    elems.append(Paragraph("Signals Detected", h2))
    if reasons:
        for r in reasons:
            elems.append(Paragraph(f"• {r}", body))
    else:
        elems.append(Paragraph("No heuristic flags were raised above threshold for this file.", body))
    elems.append(Spacer(1, 16))

    elems.append(Paragraph("Raw Computed Metrics", h2))
    metric_rows = [["Metric", "Value"]]
    for k, v in metrics.items():
        if isinstance(v, (int, float, str)):
            metric_rows.append([k, f"{v:.4f}" if isinstance(v, float) else str(v)])
    mt = Table(metric_rows, colWidths=[3 * inch, 3.3 * inch])
    mt.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
    ]))
    elems.append(mt)

    if extra_images:
        for caption, img_bytes in extra_images:
            elems.append(Spacer(1, 14))
            elems.append(Paragraph(caption, h2))
            elems.append(RLImage(io.BytesIO(img_bytes), width=5 * inch, height=3 * inch))

    elems.append(Spacer(1, 20))
    elems.append(Paragraph("Chain-of-Custody / Integrity Note", h2))
    elems.append(Paragraph(
        "This report includes a SHA-256 cryptographic hash of the submitted file content, computed at analysis "
        "time and logged with a UTC timestamp in this session's local integrity ledger. This provides tamper-evidence "
        "(any change to the file changes its hash) but is <b>not</b> a blockchain, is not independently "
        "timestamped by a third party, and does not by itself establish legal chain of custody.",
        body))

    doc.build(elems)
    buf.seek(0)
    return buf.read()


def fig_to_png_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ======================================================================================
# UI
# ======================================================================================

init_state()

st.title("🛡️ Deepfake Defense & Synthetic Media Validator")
st.caption("Offline, open-source heuristic screening for images, video, and audio — no API keys, no cloud services.")

with st.expander("⚠️ Read before use — scope & limitations", expanded=False):
    st.markdown("""
This tool runs **transparent statistical heuristics** — frequency-domain analysis, noise-residual
analysis, EXIF metadata inspection, facial temporal-consistency proxies, blink-rate proxies, and
spectral/prosodic anomaly detection. All computation happens **locally in this session**; no data is
sent to any external API or paid cloud service.

**What this tool is NOT:**
- Not a trained deep-learning deepfake classifier (no pretrained detector weights are bundled or downloaded)
- Not a certified forensic or court-admissible evidence system
- Not a live meeting/PBX/email-platform integration
- Not a blockchain-anchored authenticity system (it provides a local SHA-256 integrity log only)

Use this as a **first-pass screening aid** to prioritize what deserves closer human/expert review —
not as a final determination of authenticity.
""")

tab_image, tab_video, tab_audio, tab_ledger, tab_about = st.tabs(
    ["🖼️ Image / Document", "🎬 Video", "🎙️ Audio", "📒 Integrity Ledger", "ℹ️ About"]
)

# --------------------------------------------------------------------------------------
# IMAGE TAB
# --------------------------------------------------------------------------------------
with tab_image:
    st.subheader("Image & Document Forensics")
    st.write("Detects GAN/diffusion frequency artifacts, recompression inconsistencies (ELA), "
             "abnormal noise texture, and metadata red flags.")

    if not CV2_OK:
        st.error(
            "OpenCV (cv2) failed to load in this environment, so image analysis is unavailable.\n\n"
            f"Underlying error: `{CV2_IMPORT_ERROR}`\n\n"
            "**Fix:** add a `packages.txt` file (next to `requirements.txt`) containing:\n"
            "```\nlibgl1\nlibglib2.0-0\nlibsm6\nlibxext6\nlibxrender1\nffmpeg\n```\n"
            "then reboot the app. This installs system libraries `opencv-python-headless` needs "
            "that aren't present on minimal cloud images by default."
        )
        img_file = None
    else:
        img_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"], key="img_up")

    if img_file is not None:
        raw = img_file.getvalue()
        content_hash = sha256_bytes(raw)
        pil_img = Image.open(io.BytesIO(raw))

        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(pil_img, caption=f"Uploaded: {img_file.name}", use_container_width=True)

        with st.spinner("Running forensic analysis..."):
            result = analyze_image(pil_img)

        badge, level = risk_badge(result["heuristic_score"])
        with col2:
            st.metric("Heuristic Concern Score", f"{result['heuristic_score']:.0f} / 100", badge)
            st.progress(int(result["heuristic_score"]))
            st.write(f"**SHA-256:** `{content_hash[:24]}...`")

        st.markdown("#### Signals Detected")
        if result["reasons"]:
            for r in result["reasons"]:
                st.warning(r)
        else:
            st.success("No heuristic flags raised above threshold.")

        st.markdown("#### Explainability Views")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Error Level Analysis (ELA)** — brighter regions = more recompression inconsistency")
            ela_norm = cv2.normalize(result["ela_diff_map"], None, 0, 255, cv2.NORM_MINMAX)
            st.image(ela_norm.astype(np.uint8), use_container_width=True)
        with c2:
            st.markdown("**Frequency Spectrum (log magnitude)** — periodic ring patterns can indicate GAN/diffusion upsampling")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(result["fft_magnitude"], cmap="inferno")
            ax.axis("off")
            st.pyplot(fig)

        with st.expander("Raw metrics & EXIF metadata"):
            st.json({
                "ela_score": result["ela_score"],
                "fft_ratio": result["fft_ratio"],
                "noise_score": result["noise_score"],
            })
            st.write("**EXIF data found:**")
            st.json(result["exif_info"] if result["exif_info"] else {"note": "none found"})

        if st.button("📄 Generate PDF Forensic Report", key="img_pdf"):
            if REPORTLAB_OK:
                fig, ax = plt.subplots(figsize=(5, 3))
                ax.imshow(result["fft_magnitude"], cmap="inferno")
                ax.axis("off")
                ax.set_title("Frequency Spectrum")
                png_bytes = fig_to_png_bytes(fig)

                pdf_bytes = build_pdf_report(
                    "Image / Document Forensics", img_file.name, content_hash,
                    {"ela_score": result["ela_score"], "fft_ratio": result["fft_ratio"],
                     "noise_score": result["noise_score"]},
                    result["reasons"], result["heuristic_score"],
                    extra_images=[("Frequency Spectrum", png_bytes)],
                )
                st.session_state.ledger.append(
                    new_ledger_entry(img_file.name, content_hash, "image", badge, result["heuristic_score"])
                )
                st.download_button("⬇️ Download PDF Report", pdf_bytes,
                                    file_name=f"report_{img_file.name}.pdf", mime="application/pdf")
            else:
                st.error("reportlab is not installed — PDF export unavailable.")

# --------------------------------------------------------------------------------------
# VIDEO TAB
# --------------------------------------------------------------------------------------
with tab_video:
    st.subheader("Video Deepfake Screening")
    st.write("Analyzes facial temporal consistency, blink-rate proxy, and luminance flicker "
             "across sampled frames (up to 300 frames for performance).")

    if not CV2_OK:
        st.error(
            "OpenCV (cv2) failed to load in this environment, so video analysis is unavailable.\n\n"
            f"Underlying error: `{CV2_IMPORT_ERROR}`\n\n"
            "**Fix:** add a `packages.txt` file (next to `requirements.txt`) containing:\n"
            "```\nlibgl1\nlibglib2.0-0\nlibsm6\nlibxext6\nlibxrender1\nffmpeg\n```\n"
            "then reboot the app."
        )
        vid_file = None
    else:
        vid_file = st.file_uploader("Upload a video (MP4/MOV/AVI)", type=["mp4", "mov", "avi", "mkv"], key="vid_up")

    if vid_file is not None:
        raw = vid_file.getvalue()
        content_hash = sha256_bytes(raw)

        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(vid_file.name)[1]) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        progress_bar = st.progress(0)
        status = st.empty()

        def cb(p):
            progress_bar.progress(p)
            status.text(f"Analyzing frames... {int(p*100)}%")

        with st.spinner("Running video forensic analysis (this can take a moment)..."):
            vresult = analyze_video(tmp_path, progress_cb=cb)
        progress_bar.progress(1.0)
        status.empty()

        os.unlink(tmp_path)

        badge, level = risk_badge(vresult["heuristic_score"])
        col1, col2 = st.columns([1, 1])
        with col1:
            if vresult["thumbnail"] is not None:
                st.image(cv2.cvtColor(vresult["thumbnail"], cv2.COLOR_BGR2RGB),
                          caption="Sample frame with face detection", use_container_width=True)
        with col2:
            st.metric("Heuristic Concern Score", f"{vresult['heuristic_score']:.0f} / 100", badge)
            st.progress(int(vresult["heuristic_score"]))
            st.write(f"**Frames analyzed:** {vresult['frames_analyzed']} @ {vresult['fps']:.1f} fps "
                     f"({vresult['duration_sec']:.1f}s)")
            st.write(f"**Face detection rate:** {vresult['face_detection_rate']*100:.0f}%")
            st.write(f"**SHA-256:** `{content_hash[:24]}...`")

        st.markdown("#### Signals Detected")
        if vresult["reasons"]:
            for r in vresult["reasons"]:
                st.warning(r)
        else:
            st.success("No heuristic flags raised above threshold.")

        st.markdown("#### Temporal Signal Traces")
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Blink-rate proxy", f"{vresult['blink_rate_per_min']:.1f} /min",
                       help="Typical relaxed conversational range is roughly 12-20/min. This is a noisy Haar-cascade proxy, not a clinical measurement.")
            st.metric("Facial jitter (std)", f"{vresult['temporal_jitter_std']:.3f}",
                       help="Frame-to-frame face-center displacement, normalized by face width.")
        with c2:
            st.metric("Luminance flicker score", f"{vresult['flicker_score']:.2f}",
                       help="Frequency-domain irregularity in per-frame brightness.")
            if len(vresult["luma_trace"]) > 1:
                fig, ax = plt.subplots(figsize=(4, 2))
                ax.plot(vresult["luma_trace"], linewidth=1)
                ax.set_title("Mean luminance per frame", fontsize=9)
                ax.set_xlabel("frame", fontsize=8)
                st.pyplot(fig)

        if st.button("📄 Generate PDF Forensic Report", key="vid_pdf"):
            if REPORTLAB_OK:
                fig, ax = plt.subplots(figsize=(5, 2.5))
                ax.plot(vresult["luma_trace"], linewidth=1)
                ax.set_title("Mean Luminance Per Frame")
                png_bytes = fig_to_png_bytes(fig)

                metrics_for_pdf = {k: v for k, v in vresult.items()
                                    if isinstance(v, (int, float, str))}
                pdf_bytes = build_pdf_report(
                    "Video Deepfake Screening", vid_file.name, content_hash,
                    metrics_for_pdf, vresult["reasons"], vresult["heuristic_score"],
                    extra_images=[("Luminance Trace", png_bytes)],
                )
                st.session_state.ledger.append(
                    new_ledger_entry(vid_file.name, content_hash, "video", badge, vresult["heuristic_score"])
                )
                st.download_button("⬇️ Download PDF Report", pdf_bytes,
                                    file_name=f"report_{vid_file.name}.pdf", mime="application/pdf")
            else:
                st.error("reportlab is not installed — PDF export unavailable.")

# --------------------------------------------------------------------------------------
# AUDIO TAB
# --------------------------------------------------------------------------------------
with tab_audio:
    st.subheader("Audio Synthesis Screening")
    st.write("Analyzes mel-spectrogram texture, pitch (f0) micro-variation, spectral flatness, "
             "and high-frequency energy distribution for signs of synthetic speech.")

    if not LIBROSA_OK:
        st.error("librosa is not installed in this environment — audio analysis unavailable.")
    else:
        aud_file = st.file_uploader("Upload audio (WAV/MP3/M4A)", type=["wav", "mp3", "m4a", "ogg", "flac"], key="aud_up")

        if aud_file is not None:
            raw = aud_file.getvalue()
            content_hash = sha256_bytes(raw)

            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(aud_file.name)[1]) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name

            with st.spinner("Running audio forensic analysis..."):
                try:
                    aresult = analyze_audio(tmp_path)
                    error = None
                except Exception as e:
                    aresult = None
                    error = str(e)
            os.unlink(tmp_path)

            if error:
                st.error(f"Could not analyze this file: {error}")
            else:
                st.audio(raw)
                badge, level = risk_badge(aresult["heuristic_score"])

                col1, col2 = st.columns([1, 1])
                with col1:
                    st.metric("Heuristic Concern Score", f"{aresult['heuristic_score']:.0f} / 100", badge)
                    st.progress(int(aresult["heuristic_score"]))
                with col2:
                    st.write(f"**Duration:** {aresult['duration_sec']:.1f}s")
                    st.write(f"**SHA-256:** `{content_hash[:24]}...`")

                st.markdown("#### Signals Detected")
                if aresult["reasons"]:
                    for r in aresult["reasons"]:
                        st.warning(r)
                else:
                    st.success("No heuristic flags raised above threshold.")

                st.markdown("#### Explainability Views")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Mel-Spectrogram**")
                    fig, ax = plt.subplots(figsize=(4, 3))
                    try:
                        librosa.display.specshow(aresult["mel_db"], sr=aresult["sample_rate"],
                                                  x_axis="time", y_axis="mel", ax=ax)
                    except Exception:
                        ax.imshow(aresult["mel_db"], aspect="auto", origin="lower", cmap="magma")
                    ax.set_title("Mel-Spectrogram (dB)", fontsize=9)
                    st.pyplot(fig)
                with c2:
                    st.markdown("**Waveform**")
                    fig2, ax2 = plt.subplots(figsize=(4, 3))
                    ax2.plot(aresult["waveform"], linewidth=0.5)
                    ax2.set_title("Waveform", fontsize=9)
                    st.pyplot(fig2)

                with st.expander("Raw metrics"):
                    st.json({k: v for k, v in aresult.items() if isinstance(v, (int, float, str))})

                if st.button("📄 Generate PDF Forensic Report", key="aud_pdf"):
                    if REPORTLAB_OK:
                        fig3, ax3 = plt.subplots(figsize=(5, 2.5))
                        ax3.plot(aresult["waveform"], linewidth=0.5)
                        ax3.set_title("Waveform")
                        png_bytes = fig_to_png_bytes(fig3)

                        metrics_for_pdf = {k: v for k, v in aresult.items()
                                            if isinstance(v, (int, float, str))}
                        pdf_bytes = build_pdf_report(
                            "Audio Synthesis Screening", aud_file.name, content_hash,
                            metrics_for_pdf, aresult["reasons"], aresult["heuristic_score"],
                            extra_images=[("Waveform", png_bytes)],
                        )
                        st.session_state.ledger.append(
                            new_ledger_entry(aud_file.name, content_hash, "audio", badge, aresult["heuristic_score"])
                        )
                        st.download_button("⬇️ Download PDF Report", pdf_bytes,
                                            file_name=f"report_{aud_file.name}.pdf", mime="application/pdf")
                    else:
                        st.error("reportlab is not installed — PDF export unavailable.")

# --------------------------------------------------------------------------------------
# LEDGER TAB
# --------------------------------------------------------------------------------------
with tab_ledger:
    st.subheader("📒 Local Integrity Ledger")
    st.write("Every generated report is logged here with a SHA-256 content hash and UTC timestamp "
             "for this session. This is a **local tamper-evidence log**, not a blockchain and not a "
             "substitute for formal legal chain-of-custody procedures.")

    if st.session_state.ledger:
        st.dataframe(st.session_state.ledger, use_container_width=True)
        ledger_json = json.dumps(st.session_state.ledger, indent=2)
        st.download_button("⬇️ Download Ledger (JSON)", ledger_json,
                            file_name="integrity_ledger.json", mime="application/json")
    else:
        st.info("No reports generated yet in this session. Generate a report from the Image, Video, "
                "or Audio tabs to add an entry here.")

# --------------------------------------------------------------------------------------
# ABOUT TAB
# --------------------------------------------------------------------------------------
with tab_about:
    st.subheader("About this tool")
    st.markdown("""
**What it does:** Runs a set of transparent, inspectable statistical heuristics over images, video,
and audio to flag signals *associated with* synthetic or manipulated media — frequency-domain
artifacts, noise-texture anomalies, metadata inconsistencies, facial temporal jitter, blink-rate
proxies, luminance flicker, spectral flatness, and pitch micro-variation.

**How scoring works:** Each modality computes a 0–100 "heuristic concern score" built from simple,
documented rules (e.g. "if frequency-ring energy ratio exceeds X, add Y points"). Every rule that
fires is shown to you in plain language — nothing is hidden in a black box.

**What it deliberately does NOT claim to be:**
- A trained deep-learning deepfake classifier — no pretrained detector weights are bundled
- A real-time WebRTC/Zoom/Teams/Webex meeting plugin
- A PBX/vishing call-interception system
- A blockchain-anchored or C2PA-certified authenticity system
- A court-admissible or legally certified forensic tool

**Why:** Overclaiming detection accuracy on synthetic media is actively harmful — false confidence
in either direction (wrongly clearing a fake, or wrongly accusing real media) can cause real damage.
This tool is built to be honest about what simple, transparent signal processing can and cannot tell
you, so it's useful as a triage aid rather than a false oracle.

**Tech stack:** Streamlit, OpenCV, NumPy/SciPy, librosa, Pillow, Matplotlib, ReportLab — all
open-source, all running locally, no API keys required.
""")

st.divider()
st.caption("Deepfake Defense & Synthetic Media Validator · Offline heuristic screening tool · "
           "Not a certified forensic system · Built with open-source Python")