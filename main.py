import base64
import hashlib
import os
import re
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq

from mrz_validator import validate_mrz
from ocr_engine import run_ocr
from schemas import (
    AnomalyDetectionResult,
    BiometricResult,
    ExtractedDocumentData,
    MRZValidationResult,
    VerificationResponse,
)
from vision_forencis import analyze_document

load_dotenv()
_groq_client = None
app = FastAPI(title="NexusMind Gateway", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "nexusmind.db"


def _get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.execute("PRAGMA busy_timeout = 10000;")
    return conn


def init_db():
    try:
        with _get_db_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verifications (
                    session_id TEXT PRIMARY KEY,
                    created_at TEXT,
                    document_name TEXT,
                    document_type TEXT,
                    status TEXT,
                    risk_score REAL,
                    audit_hash TEXT,
                    evidence_chain TEXT
                )
                """
            )
            conn.commit()
    except sqlite3.Error as exc:
        print(f"DB init warning: {exc}")


init_db()


def generate_ela_heatmap_base64(image_path: str) -> str:
    """
    Generates a targeted forensic heatmap highlighting ONLY high-variance
    pixel anomalies and tampered regions (e.g., photo seams, altered digits),
    leaving untouched areas dark/subdued.
    """
    try:
        orig = cv2.imread(image_path)
        if orig is None:
            return ""

        # 1. Compute standard Error Level Analysis (ELA) diff
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90]
        _, encimg = cv2.imencode(".jpg", orig, encode_param)
        recompressed = cv2.imdecode(encimg, 1)
        diff = cv2.absdiff(orig, recompressed)

        # 2. Convert to grayscale to evaluate anomaly intensity
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

        # 3. Suppress uniform background compression noise (noise thresholding)
        _, thresh = cv2.threshold(diff_gray, 18, 255, cv2.THRESH_TOZERO)

        # 4. Enhance localized anomaly contrast using dilation & scaling
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        enhanced_diff = cv2.dilate(thresh, kernel, iterations=2)
        enhanced_diff = cv2.convertScaleAbs(enhanced_diff, alpha=15)

        # 5. Generate heatmap only where anomalies crossed the threshold
        heatmap = cv2.applyColorMap(enhanced_diff, cv2.COLORMAP_JET)

        # 6. Create mask: keep unmodified areas dark indigo, highlight anomaly hotspots
        mask = cv2.threshold(enhanced_diff, 30, 255, cv2.THRESH_BINARY)[1]
        mask_3ch = cv2.merge([mask, mask, mask])

        dark_base = (orig * 0.15).astype(np.uint8)
        anomaly_overlay = cv2.bitwise_and(heatmap, mask_3ch)
        final_heatmap = cv2.addWeighted(dark_base, 0.6, anomaly_overlay, 1.4, 0)

        _, png_buf = cv2.imencode(".png", final_heatmap)
        b64 = base64.b64encode(png_buf.tobytes()).decode("utf-8")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return ""


def compare_faces_basic(doc_path: str, live_path: str) -> tuple[bool, float, str]:
    """
    Lightweight face check using OpenCV Haar cascade + histogram correlation.
    Replace or wrap with DeepFace if installed and fast on your machine.
    """
    try:
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        doc_img = cv2.imread(doc_path)
        live_img = cv2.imread(live_path)
        if doc_img is None or live_img is None:
            return False, 0.0, "Could not decode face images."

        doc_gray = cv2.cvtColor(doc_img, cv2.COLOR_BGR2GRAY)
        live_gray = cv2.cvtColor(live_img, cv2.COLOR_BGR2GRAY)

        doc_faces = face_cascade.detectMultiScale(doc_gray, 1.1, 4)
        live_faces = face_cascade.detectMultiScale(live_gray, 1.1, 4)

        if len(live_faces) == 0:
            return False, 0.25, "No face detected in live_frame."

        lx, ly, lw, lh = max(live_faces, key=lambda f: f[2] * f[3])
        live_crop = cv2.resize(live_gray[ly : ly + lh, lx : lx + lw], (128, 128))

        if len(doc_faces) > 0:
            dx, dy, dw, dh = max(doc_faces, key=lambda f: f[2] * f[3])
            target_crop = cv2.resize(doc_gray[dy : dy + dh, dx : dx + dw], (128, 128))
        else:
            target_crop = cv2.resize(doc_gray, (128, 128))

        hist_a = cv2.calcHist([live_crop], [0], None, [64], [0, 256])
        hist_b = cv2.calcHist([target_crop], [0], None, [64], [0, 256])
        cv2.normalize(hist_a, hist_a)
        cv2.normalize(hist_b, hist_b)

        corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
        score = round(max(0.0, min(1.0, (corr + 1.0) / 2.0)), 2)
        matched = score >= 0.55
        note = (
            f"Face detected in live frame; similarity score={score:.2f}."
            if matched
            else f"Face similarity low (score={score:.2f}); manual review advised."
        )
        return matched, score, note
    except Exception as exc:
        return False, 0.0, f"Biometric check error: {exc}"


def deskew_image(image_path: str) -> str:
    try:
        img = cv2.imread(image_path)
        if img is None:
            return image_path

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_not(gray)
        coords = np.column_stack(np.where(gray > 0))
        if coords.size == 0:
            return image_path

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        # Only rotate if noticeably tilted (between 1 and 35 degrees)
        if 1.0 < abs(angle) < 35.0:
            (h, w) = img.shape[:2]
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                img,
                matrix,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            cv2.imwrite(image_path, rotated)
    except Exception:
        pass

    return image_path


def extract_fallback_fields(ocr_data: dict) -> tuple[str | None, str | None]:
    raw_lines = [
        w.get("text", "").strip()
        for w in ocr_data.get("words", [])
        if w.get("text", "").strip()
    ]

    dob_value = None
    name_value = None

    date_pattern = re.compile(r"\b(\d{2}[/-]\d{2}[/-]\d{4}|\d{4})\b")
    skip_keywords = {
        "GOVERNMENT",
        "INDIA",
        "INCOME",
        "TAX",
        "DEPARTMENT",
        "PERMANENT",
        "ACCOUNT",
        "NUMBER",
        "CARD",
        "MALE",
        "FEMALE",
        "DOB",
        "YOB",
        "YEAR OF BIRTH",
        "DATE OF BIRTH",
        "ADDRESS",
    }

    for i, line in enumerate(raw_lines):
        upper = line.upper()

        if not dob_value and ("DOB" in upper or "YOB" in upper or "BIRTH" in upper):
            match = date_pattern.search(line)
            if match:
                dob_value = match.group(1)
            elif i + 1 < len(raw_lines):
                next_match = date_pattern.search(raw_lines[i + 1])
                if next_match:
                    dob_value = next_match.group(1)

        if not dob_value:
            match = date_pattern.search(line)
            if match and ("/" in match.group(1) or "-" in match.group(1)):
                dob_value = match.group(1)

        if (
            not name_value
            and len(line) >= 3
            and re.fullmatch(r"[A-Za-z][A-Za-z\s.]{1,50}", line)
            and not any(kw in upper for kw in skip_keywords)
        ):
            name_value = line.title()

    return name_value, dob_value


def _get_groq_client():
    global _groq_client
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    if _groq_client is None:
        _groq_client = Groq(api_key=api_key)
    return _groq_client


def _fallback_evidence_chain(is_mrz_valid: bool, forensics_data: dict) -> str:
    parts = [
        (
            "MRZ validation passed: all available ICAO checksum checks matched."
            if is_mrz_valid
            else "MRZ validation failed: "
            + ("; ".join(forensics_data.get("mrz_errors", [])) or "checksum mismatch.")
        ),
        (
            "Pixel-forensics check flagged high-risk visual anomalies."
            if forensics_data.get("risk_level") == "HIGH"
            else f"Pixel-forensics check returned {str(forensics_data.get('risk_level', 'LOW')).lower()} risk."
        ),
    ]
    reasons = forensics_data.get("reasons", [])
    if reasons:
        parts.append("Forensic findings: " + "; ".join(reasons) + ".")
    return " ".join(parts)


def generate_evidence_chain(is_mrz_valid: bool, forensics_data: dict) -> str:
    """Generate a concise XAI explanation via Groq with a deterministic fallback."""
    fallback = _fallback_evidence_chain(is_mrz_valid, forensics_data)
    client = _get_groq_client()
    if client is None:
        return fallback

    reasons_text = ", ".join(forensics_data.get("reasons", [])) or "None"
    errors_text = ", ".join(forensics_data.get("mrz_errors", [])) or "None"
    risk_level = forensics_data.get("risk_level", "LOW")
    ela_score = forensics_data.get("ela_score", "N/A")

    prompt = (
        "You are an Explainable AI assistant for a document verification system. "
        "Write 2 concise, factual sentences explaining why this document passed or was flagged "
        "for a screening officer.\n"
        f"- MRZ Checksum Valid: {is_mrz_valid}\n"
        f"- MRZ Errors: {errors_text}\n"
        f"- Forensics Risk Level: {risk_level}\n"
        f"- ELA Score: {ela_score}\n"
        f"- Forensic Reasons: {reasons_text}"
    )

    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Be concise, factual, and clear."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=150,
            timeout=8.0,
        )
        content = (completion.choices[0].message.content or "").strip()
        return content if content else fallback
    except Exception:
        return fallback


@app.get("/api/v1/history")
def get_history():
    try:
        with _get_db_connection() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM verifications ORDER BY created_at DESC LIMIT 50"
            ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail=f"Database read failed: {exc}")


@app.post("/api/v1/verify", response_model=VerificationResponse)
async def verify_document(
    document_image: UploadFile = File(...),
    live_frame: UploadFile = File(None),
):
    session_id = f"nx_{uuid.uuid4().hex[:8]}"
    safe_doc_name = os.path.basename(document_image.filename or "doc.jpg")
    temp_doc_path = f"temp_doc_{session_id}_{safe_doc_name}"
    temp_live_path = None

    try:
        with open(temp_doc_path, "wb") as buffer:
            shutil.copyfileobj(document_image.file, buffer)

        if live_frame is not None:
            safe_live_name = os.path.basename(live_frame.filename or "frame.jpg")
            temp_live_path = f"temp_live_{session_id}_{safe_live_name}"
            with open(temp_live_path, "wb") as buffer:
                shutil.copyfileobj(live_frame.file, buffer)

        deskew_image(temp_doc_path)

        try:
            ocr_data = run_ocr(temp_doc_path) or {}
        except Exception as exc:
            print(f"OCR warning for {session_id}: {exc}")
            ocr_data = {"words": []}

        try:
            forensics_data = analyze_document(temp_doc_path, save_ela=False) or {}
        except Exception as exc:
            print(f"Forensics warning for {session_id}: {exc}")
            forensics_data = {
                "suspicion_score": 25.0,
                "risk_level": "MEDIUM",
                "ela_score": 0.0,
                "reasons": [f"Forensic analysis fallback due to input error: {exc}"],
            }

        heatmap_b64 = generate_ela_heatmap_base64(temp_doc_path)

        detected_lines = [
            w.get("text", "").strip().upper().replace(" ", "")
            for w in ocr_data.get("words", [])
            if w.get("text")
        ]
        mrz_candidates = [line for line in detected_lines if len(line) == 44]

        mrz_present = len(mrz_candidates) >= 2
        if mrz_present:
            try:
                mrz_result = validate_mrz(mrz_candidates[-2], mrz_candidates[-1])
                is_mrz_valid = bool(mrz_result.valid)
            except Exception as exc:
                print(f"MRZ validation error for {session_id}: {exc}")
                mrz_result = None
                is_mrz_valid = False
        else:
            mrz_result = None
            is_mrz_valid = False

        forensic_score = float(forensics_data.get("suspicion_score", 0.0) or 0.0)
        is_pixel_tampered = forensics_data.get("risk_level") == "HIGH"
        reasons_list = forensics_data.get("reasons", [])
        forensic_reasons = (
            ", ".join(reasons_list) if reasons_list else "No major pixel anomalies"
        )

        if live_frame is not None and temp_live_path:
            is_live_match, bio_conf, bio_note = compare_faces_basic(
                temp_doc_path, temp_live_path
            )
        else:
            is_live_match = False
            bio_conf = 0.0
            bio_note = "No live_frame submitted; biometric check skipped."

        if mrz_present and not is_mrz_valid:
            risk_score = max(95.0, forensic_score)
            status = "FLAGGED"
            mrz_errors = getattr(mrz_result, "errors", []) if mrz_result else []
            mrz_note = f"MRZ checksum mismatch ({', '.join(mrz_errors)})."
        elif not mrz_present:
            risk_score = forensic_score
            status = "FLAGGED" if is_pixel_tampered else "PASSED"
            mrz_note = "No 44-char MRZ lines detected; relied on visual/forensic checks."
        else:
            base_score = (
                forensic_score if not is_pixel_tampered else max(95.0, forensic_score)
            )
            if live_frame is not None and not is_live_match:
                base_score = max(base_score, 65.0)
            risk_score = base_score
            status = (
                "FLAGGED"
                if (is_pixel_tampered or risk_score >= 60.0)
                else "PASSED"
            )
            mrz_note = "All ICAO MRZ checksums passed."

        risk_score = max(0.0, min(100.0, round(risk_score, 2)))

        ai_evidence = generate_evidence_chain(
            is_mrz_valid,
            {
                "mrz_errors": getattr(mrz_result, "errors", []) if mrz_result else [],
                "risk_level": forensics_data.get("risk_level", "LOW"),
                "ela_score": forensics_data.get("ela_score", 0.0),
                "reasons": forensics_data.get("reasons", []),
            },
        )

        evidence_chain = (
            f"[Decision: {status} | Risk: {risk_score}/100] "
            f"1) MRZ/OCR: {mrz_note} "
            f"2) Pixel Forensics: Risk={forensics_data.get('risk_level', 'LOW')} "
            f"(score={forensic_score}, signals: {forensic_reasons}). "
            f"3) Biometrics: {bio_note} "
            f"4) Explanation: {ai_evidence}"
        )

        doc_number = mrz_result.passport_number if mrz_result else "N/A"
        doc_type = (
            (mrz_result.document_type or "Passport")
            if mrz_result
            else "Document"
        )
        calc_checksum = (
            str(mrz_result.field_checks[0].computed)
            if (mrz_result and getattr(mrz_result, "field_checks", None))
            else ("N/A" if not mrz_present else "0")
        )

        payload_string = (
            f"{session_id}:{doc_number}:{risk_score}:{status}:{evidence_chain}"
        )
        audit_hash = hashlib.sha256(payload_string.encode()).hexdigest()

        created_at = datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")
        try:
            with _get_db_connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO verifications
                    (session_id, created_at, document_name, document_type, status, risk_score, audit_hash, evidence_chain)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        created_at,
                        safe_doc_name,
                        doc_type,
                        status,
                        risk_score,
                        audit_hash,
                        evidence_chain,
                    ),
                )
                conn.commit()
        except sqlite3.Error as exc:
            print(f"DB write warning for {session_id}: {exc}")

        fallback_name, fallback_dob = extract_fallback_fields(ocr_data)
        full_name = (
            f"{mrz_result.given_names} {mrz_result.surname}".strip()
            if mrz_result
            else fallback_name
        )
        extracted_dob = (
            (mrz_result.date_of_birth or None) if mrz_result else fallback_dob
        )

        return VerificationResponse(
            session_id=session_id,
            risk_score=risk_score,
            status=status,
            extracted_data=ExtractedDocumentData(
                full_name=full_name or None,
                document_type=doc_type,
                date_of_birth=extracted_dob,
                expiry_date=(mrz_result.expiry_date or None) if mrz_result else None,
                nationality=(mrz_result.nationality or None) if mrz_result else None,
                mrz_validation=MRZValidationResult(
                    document_number=doc_number,
                    is_valid_checksum=is_mrz_valid,
                    calculated_checksum=calc_checksum,
                ),
            ),
            forensics=AnomalyDetectionResult(
                pixel_tamper_detected=is_pixel_tampered,
                ela_anomaly_score=float(forensics_data.get("ela_score", 0.0) or 0.0),
                gradcam_heatmap_base64=heatmap_b64 or "Unavailable",
            ),
            biometrics=BiometricResult(
                is_live_match=is_live_match,
                confidence_score=bio_conf,
            ),
            evidence_chain=evidence_chain,
            audit_hash=audit_hash,
        )
    finally:
        for path in (temp_doc_path, temp_live_path):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass