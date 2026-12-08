"""PII detection and masking so no personal details appear on the dashboard."""

from __future__ import annotations

import re
from typing import Dict, Optional

import pandas as pd

# 12-digit Aadhaar-like numbers (with optional spaces or hyphens)
AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")

# Indian mobile numbers (+91 / 0 prefix optional, 10 digits starting with 6-9)
PHONE_RE = re.compile(r"(?:\+91[\s-]?)?(?<!\d)[6-9]\d{4}[\s-]?\d{5}(?!\d)")

# Email addresses
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Common inline name introductions and contact phrases (case-insensitive prefix, Title-Case name)
NAME_CONTEXT_RE = re.compile(
    r"\b(?i:i am|my name is|name\s*:|contact|complainant\s*:)\s+"
    r"([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?)"
)

# Simple street/house address patterns
ADDRESS_RE = re.compile(
    r"\b(?:H\.?\s*No\.?|Door\s*No\.?|House\s*No\.?|Plot\s*No\.?)\s*[:#-]?\s*[A-Za-z0-9/-]+",
    flags=re.IGNORECASE,
)


def mask_pii_text(
    text: str,
    known_name: Optional[str] = None,
    known_phone: Optional[str] = None,
) -> str:
    """Mask Aadhaar-like IDs, phone numbers, emails, door numbers, and names."""
    if not isinstance(text, str):
        return ""

    masked = text
    if known_name is not None and len(str(known_name).strip()) > 2:
        masked = re.sub(
            re.escape(str(known_name).strip()), "[NAME_MASKED]", masked, flags=re.IGNORECASE
        )
    if known_phone is not None and len(str(known_phone).strip()) >= 6:
        masked = masked.replace(str(known_phone).strip(), "[PHONE_MASKED]")

    masked = AADHAAR_RE.sub("[ID_MASKED]", masked)
    masked = EMAIL_RE.sub("[EMAIL_MASKED]", masked)
    masked = PHONE_RE.sub("[PHONE_MASKED]", masked)
    masked = ADDRESS_RE.sub("[ADDRESS_MASKED]", masked)
    masked = NAME_CONTEXT_RE.sub(r"\1 [NAME_MASKED]", masked)
    return masked


def mask_complaint_record(
    record: Dict[str, object],
    complainant_seq: int = 1,
) -> Dict[str, object]:
    """Return a dashboard-safe copy of a complaint record with all PII masked."""
    safe = dict(record)
    known_name = str(safe.get("fake_name") or safe.get("name") or "")
    known_phone = str(safe.get("fake_phone") or safe.get("phone") or "")

    safe["complainant_label"] = f"Complainant #{1000 + complainant_seq}"
    safe["text_masked"] = mask_pii_text(
        str(safe.get("text", "")),
        known_name=known_name or None,
        known_phone=known_phone or None,
    )
    safe["text"] = safe["text_masked"]

    for pii_col in ("fake_name", "fake_phone", "name", "phone", "email", "address"):
        if pii_col in safe:
            safe[pii_col] = "[MASKED]"
    return safe


def mask_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Mask all PII columns and complaint text across a DataFrame for display."""
    out = df.copy()
    names = out["fake_name"] if "fake_name" in out.columns else [None] * len(out)
    phones = out["fake_phone"] if "fake_phone" in out.columns else [None] * len(out)

    out["text"] = [
        mask_pii_text(str(t), known_name=n if pd.notna(n) else None, known_phone=p if pd.notna(p) else None)
        for t, n, p in zip(out["text"], names, phones)
    ]
    out["complainant_label"] = [f"Complainant #{1001 + i}" for i in range(len(out))]

    for col in ("fake_name", "fake_phone", "name", "phone", "email", "address"):
        if col in out.columns:
            out = out.drop(columns=[col])
    return out
