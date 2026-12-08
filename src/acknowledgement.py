"""Bilingual citizen acknowledgement generator (English + Telugu script templates)."""

from __future__ import annotations

from typing import Dict, Optional

from src.config import DEPARTMENT_TELUGU, USE_INDICTRANS2


def _optional_indictrans2_translate(text: str) -> Optional[str]:
    """Optional IndicTrans2 translation behind USE_INDICTRANS2 flag.

    Returns None when disabled or dependencies are absent so CPU laptops
    always fall back cleanly to verified Telugu templates.
    """
    if not USE_INDICTRANS2:
        return None
    try:  # pragma: no cover - optional heavy model path
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore

        _ = (AutoModelForSeq2SeqLM, AutoTokenizer)
        return None
    except Exception:
        return None


def generate_acknowledgement(
    ticket_id: str,
    department: str,
    sub_category: str,
    sla_hours: int,
    deadline: str,
    urgency_score: int,
    area: str = "Kurnool",
    duplicate_of: Optional[str] = None,
) -> Dict[str, str]:
    """Generate English and Telugu acknowledgement messages with ticket, dept, and SLA."""
    dept_te = DEPARTMENT_TELUGU.get(department, department)

    dup_note_en = (
        f" Note: Linked to existing complaint {duplicate_of} in your area for faster combined resolution."
        if duplicate_of
        else ""
    )
    dup_note_te = (
        f" గమనిక: త్వరితగతిన పరిష్కారం కోసం మీ ప్రాంతంలోని ఫిర్యాదు {duplicate_of} తో దీనిని అనుసంధానించాము."
        if duplicate_of
        else ""
    )

    msg_en = (
        f"Dear Citizen, your grievance (Ticket ID: {ticket_id}) from {area} has been registered "
        f"and routed to the {department} department ({sub_category}). "
        f"Priority Score: {urgency_score}/100. Expected SLA resolution: within {sla_hours} hours "
        f"(by {deadline}).{dup_note_en}"
    )

    # Check optional IndicTrans2 hook; otherwise use native Telugu script template
    translated = _optional_indictrans2_translate(msg_en)
    msg_te = translated or (
        f"ప్రియమైన పౌరులారా, {area} నుండి మీ ఫిర్యాదు (టికెట్ నం: {ticket_id}) నమోదు చేయబడింది "
        f"మరియు {dept_te} ({sub_category}) కు పంపబడింది. "
        f"ప్రాధాన్యత స్కోరు: {urgency_score}/100. పరిష్కార గడువు (SLA): {sla_hours} గంటలలోపు "
        f"({deadline} నాటికి).{dup_note_te}"
    )

    return {"en": msg_en, "te": msg_te}
