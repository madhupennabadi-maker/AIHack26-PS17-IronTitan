"""Pytest suite for PII masking, urgency ordering, duplicate detection, SLA, and acknowledgements."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.acknowledgement import generate_acknowledgement
from src.duplicates import DuplicateDetector
from src.pii_mask import mask_complaint_record, mask_dataframe, mask_pii_text
from src.sla import compute_sla_status
from src.urgency import score_urgency


def test_pii_masking_removes_phone_email_aadhaar_and_name() -> None:
    raw = (
        "I am Ramesh Reddy (ID 4321 8765 1234). No water in my street. "
        "Email ramesh.reddy@example.com or call +91 9876543210."
    )
    masked = mask_pii_text(raw, known_name="Ramesh Reddy", known_phone="9876543210")
    assert "Ramesh Reddy" not in masked
    assert "9876543210" not in masked
    assert "ramesh.reddy@example.com" not in masked
    assert "4321 8765 1234" not in masked
    assert "[PHONE_MASKED]" in masked
    assert "[EMAIL_MASKED]" in masked
    assert "[ID_MASKED]" in masked

    safe_rec = mask_complaint_record(
        {"text": raw, "fake_name": "Ramesh Reddy", "fake_phone": "9876543210"},
        complainant_seq=42,
    )
    assert safe_rec["complainant_label"] == "Complainant #1042"
    assert safe_rec["fake_name"] == "[MASKED]"
    assert safe_rec["fake_phone"] == "[MASKED]"


def test_mask_dataframe_handles_integer_phone_column() -> None:
    df = pd.DataFrame(
        [
            {
                "complaint_id": "KNL-1001",
                "text": "No water. Contact Suresh Rao on 9123456789.",
                "fake_name": "Suresh Rao",
                "fake_phone": 9123456789,
            }
        ]
    )
    masked_df = mask_dataframe(df)
    assert "fake_name" not in masked_df.columns
    assert "fake_phone" not in masked_df.columns
    assert masked_df.loc[0, "complainant_label"] == "Complainant #1001"
    assert "9123456789" not in masked_df.loc[0, "text"]
    assert "Suresh Rao" not in masked_df.loc[0, "text"]


def test_urgency_ordering_safety_and_health_highest() -> None:
    safety_score, _ = score_urgency(
        "Electric pole wires sparking dangerously, current shock risk!",
        department="Police & Safety",
        age_hours=1.0,
    )
    health_score, _ = score_urgency(
        "Dengue outbreak and no doctor in government hospital!",
        department="Health",
        age_hours=1.0,
    )
    routine_score, _ = score_urgency(
        "Income certificate application pending at MeeSeva office.",
        department="Revenue",
        age_hours=1.0,
    )
    assert safety_score > routine_score
    assert health_score > routine_score
    assert safety_score >= 85
    assert health_score >= 80


def test_duplicate_detection_known_pair_and_area_window() -> None:
    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.98, 0.19, 0.0, 0.0], dtype=np.float32)
    v2 /= np.linalg.norm(v2)
    v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    t0 = datetime(2026, 11, 10, 9, 0, 0)
    detector = DuplicateDetector(threshold=0.76, window_hours=24).fit(
        embeddings=np.vstack([v1, v3]),
        complaint_ids=["KNL-1001", "KNL-1002"],
        areas=["Kurnool Urban", "Adoni"],
        timestamps=[t0, t0],
    )

    dup_id, sim = detector.find_duplicate(v2, area="Kurnool Urban", timestamp=t0 + timedelta(hours=3))
    assert dup_id == "KNL-1001"
    assert sim >= 0.90

    dup_diff_area, _ = detector.find_duplicate(v2, area="Nandyal", timestamp=t0 + timedelta(hours=3))
    assert dup_diff_area is None

    dup_late, _ = detector.find_duplicate(v2, area="Kurnool Urban", timestamp=t0 + timedelta(hours=48))
    assert dup_late is None


def test_sla_statuses_and_bilingual_acknowledgement() -> None:
    created = datetime(2026, 11, 15, 10, 0, 0)
    on_track = compute_sla_status(created, "Water Supply", 75, now=created + timedelta(hours=2))
    at_risk = compute_sla_status(created, "Water Supply", 75, now=created + timedelta(hours=14))
    breached = compute_sla_status(created, "Water Supply", 75, now=created + timedelta(hours=20))

    assert on_track["sla_status"] == "on-track"
    assert at_risk["sla_status"] == "at-risk"
    assert breached["sla_status"] == "breached"

    ack = generate_acknowledgement(
        ticket_id="KNL-1042",
        department="Water Supply",
        sub_category="No Water Supply",
        sla_hours=16,
        deadline="2026-11-16 02:00",
        urgency_score=75,
        area="Kurnool Urban",
    )
    assert "KNL-1042" in ack["en"] and "Water Supply" in ack["en"]
    assert "KNL-1042" in ack["te"] and "నీటి సరఫరా శాఖ" in ack["te"]
