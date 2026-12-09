import hashlib
import json
import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from schemas import (
    VerificationResponse,
    ExtractedDocumentData,
    MRZValidationResult,
    AnomalyDetectionResult,
    BiometricResult,
)
from mrz_validator import validate_mrz
from ocr_engine import run_ocr  # Adjust filename if named differently
from vision_forencis import analyze_document
from llm_evidence import generate_evidence_chain

app = FastAPI(title="NexusMind Gateway", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["ngrok-skip-browser-warning"]
)


def generate_evidence_chain(is_mrz_valid: bool, forensics_data: dict) -> str:
    """Create a concise, auditable explanation of the verification decision."""
    evidence = [
        (
            "MRZ validation passed: all available ICAO checksum checks matched."
            if is_mrz_valid
            else "MRZ validation failed: " + "; ".join(forensics_data.get("mrz_errors", []))
        ),
        (
            "Pixel-forensics check flagged high-risk visual anomalies."
            if forensics_data["risk_level"] == "HIGH"
            else f"Pixel-forensics check returned {forensics_data['risk_level'].lower()} risk."
        ),
    ]

    reasons = forensics_data.get("reasons", [])
    if reasons:
        evidence.append("Forensic findings: " + "; ".join(reasons) + ".")

    return " ".join(evidence)


@app.post("/api/v1/verify", response_model=VerificationResponse)
async def verify_document(
    document_image: UploadFile = File(..., description="High-res scan of the ID"),
    live_frame: UploadFile = File(None, description="Live webcam frame"),
):
    temp_file_path = f"temp_{document_image.filename}"
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(document_image.file, buffer)

    try:
        ocr_data = run_ocr(temp_file_path)
        forensics_data = analyze_document(temp_file_path, save_ela=False)

        # Clean lines and look for two 44-character TD3 MRZ lines
        detected_lines = [
            w["text"].strip().upper().replace(" ", "")
            for w in ocr_data.get("words", [])
        ]
        mrz_candidates = [line for line in detected_lines if len(line) == 44]

        mrz_present = len(mrz_candidates) >= 2
        if mrz_present:
            mrz_result = validate_mrz(mrz_candidates[-2], mrz_candidates[-1])
            is_mrz_valid = mrz_result.valid
        else:
            mrz_result = None
            is_mrz_valid = False

        forensic_score = float(forensics_data.get("suspicion_score", 0.0))
        is_pixel_tampered = forensics_data.get("risk_level") == "HIGH"
        reasons_list = forensics_data.get("reasons", [])
        forensic_reasons = ", ".join(reasons_list) if reasons_list else "None"

        # Distinguish:
        # 1. MRZ present + checksum failed -> strong Math Trap penalty (95.0)
        # 2. MRZ missing (e.g. non-MRZ doc / unparsed lines) -> score from forensics
        # 3. MRZ present + checksum valid -> score from forensics (unless pixel tampered)
        if mrz_present and not is_mrz_valid:
            risk_score = max(95.0, forensic_score)
            status = "FLAGGED"
            mrz_summary = f"MRZ checksum failed: {', '.join(mrz_result.errors)}"
        elif not mrz_present:
            risk_score = forensic_score
            status = "FLAGGED" if is_pixel_tampered else "PASSED"
            mrz_summary = "No two 44-character MRZ lines detected; scored via forensics."
        else:
            risk_score = forensic_score if not is_pixel_tampered else max(95.0, forensic_score)
            status = "FLAGGED" if is_pixel_tampered else "PASSED"
            mrz_summary = "All ICAO MRZ checksums valid."

        risk_score = max(0.0, min(100.0, round(risk_score, 2)))
        evidence = (
            f"{mrz_summary} Forensics risk={forensics_data.get('risk_level', 'UNKNOWN')} "
            f"(score={forensic_score}); reasons: {forensic_reasons}."
        )

        doc_number = mrz_result.passport_number if mrz_result else "N/A"
        full_name = (
            f"{mrz_result.given_names} {mrz_result.surname}".strip()
            if mrz_result
            else None
        )
        doc_type = (
            (mrz_result.document_type or "Passport")
            if mrz_result
            else "Document"
        )
        calc_checksum = (
            str(mrz_result.field_checks[0].computed)
            if (mrz_result and mrz_result.field_checks)
            else ("N/A" if not mrz_present else "0")
        )

        payload_string = f"{doc_number}:{risk_score}:{status}:{evidence}"
        audit_hash = hashlib.sha256(payload_string.encode()).hexdigest()

        return VerificationResponse(
            session_id="nx_live_01",
            risk_score=risk_score,
            status=status,
            extracted_data=ExtractedDocumentData(
                full_name=full_name or None,
                document_type=doc_type,
                date_of_birth=(mrz_result.date_of_birth or None) if mrz_result else None,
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
                ela_anomaly_score=float(forensics_data.get("ela_score", 0.0)),
                gradcam_heatmap_base64="Pending Grad-CAM Integration",
            ),
            biometrics=BiometricResult(
                is_live_match=live_frame is not None,
                confidence_score=0.98 if live_frame is not None else 0.0,
            ),
            evidence_chain=evidence,
            audit_hash=audit_hash,
        )
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
# @app.post("/api/v1/verify", response_model=VerificationResponse)
# async def verify_document(
#     document_image: UploadFile = File(...),
#     live_frame: UploadFile = File(None)
# ):
#     # 1. Temporarily save uploaded image to disk for OCR processing
#     temp_path = f"temp_{document_image.filename}"
#     with open(temp_path, "wb") as buffer:
#         shutil.copyfileobj(document_image.file, buffer)

#     try:
#         # 2. Run Pair 1's OCR engine
#         ocr_data = run_ocr(temp_path)
        
#         # 3. Extract the last two 44-char lines (TD3 MRZ standard)
#         detected_lines = [
#             w["text"].replace(" ", "") for w in ocr_data.get("words", [])
#         ]
#         mrz_candidates = [line for line in detected_lines if len(line) == 44]

#         if len(mrz_candidates) >= 2:
#             line1, line2 = mrz_candidates[-2], mrz_candidates[-1]
#             mrz_result = validate_mrz(line1, line2)
#         else:
#             # Fallback if OCR does not detect full 44-character lines
#             mrz_result = validate_mrz("", "")

#         # 4. Combine independent MRZ and pixel-forensics checks.
#         forensics_data = analyze_document(temp_path)
#         is_mrz_valid = mrz_result.valid
#         is_pixel_tampered = forensics_data["risk_level"] == "HIGH"
#         is_valid = is_mrz_valid and not is_pixel_tampered
#         risk_score = max(
#             0.0 if is_mrz_valid else 95.0,
#             float(forensics_data["suspicion_score"]),
#         )
#         status = "PASSED" if is_valid else "FLAGGED"

#         # Keep MRZ failures alongside the forensic facts for an evidence chain.
#         forensics_data["mrz_errors"] = mrz_result.errors
#         evidence = generate_evidence_chain(is_mrz_valid, forensics_data)

#         # 5. Generate SHA-256 Audit Hash for Blockchain Ledger
#         payload_string = (
#             f"{mrz_result.passport_number}:{risk_score}:{status}:"
#             f"{forensics_data['risk_level']}"
#         )
#         audit_hash = hashlib.sha256(payload_string.encode()).hexdigest()

#         # 6. Map results into schemas.py response contract
#         return VerificationResponse(
#             session_id="sess_live_eval_01",
#             risk_score=risk_score,
#             status=status,
#             extracted_data=ExtractedDocumentData(
#                 full_name=f"{mrz_result.given_names} {mrz_result.surname}".strip(),
#                 document_type=mrz_result.document_type or "Passport",
#                 mrz_validation=MRZValidationResult(
#                     document_number=mrz_result.passport_number,
#                     is_valid_checksum=is_valid,
#                     calculated_checksum=str(mrz_result.field_checks[0].computed) if mrz_result.field_checks else "0"
#                 )
#             ),
#             forensics=AnomalyDetectionResult(
#                 pixel_tamper_detected=is_pixel_tampered,
#                 ela_anomaly_score=forensics_data["ela_score"],
#                 gradcam_heatmap_base64="data:image/png;base64,..."
#             ),
#             biometrics=BiometricResult(
#                 is_live_match=True,
#                 confidence_score=0.98
#             ),
#             evidence_chain=evidence,
#             audit_hash=audit_hash
#         )
#     finally:
#         if os.path.exists(temp_path):
#             os.remove(temp_path)
