"""SLA deadline calculation and status tracking (on-track / at-risk / breached)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, Optional

from src.config import SLA_HOURS_MATRIX
from src.urgency import urgency_tier


def get_sla_hours(department: str, urgency_score: int) -> int:
    """Look up target SLA resolution hours for a department and urgency score."""
    tier = urgency_tier(urgency_score)
    dept_slas = SLA_HOURS_MATRIX.get(
        department, {"critical": 12, "high": 24, "medium": 48, "low": 96}
    )
    return dept_slas[tier]


def compute_sla_status(
    created_at: datetime,
    department: str,
    urgency_score: int,
    now: Optional[datetime] = None,
) -> Dict[str, object]:
    """Compute SLA deadline, remaining hours, and status (on-track / at-risk / breached)."""
    ref_now = now or datetime.now()
    sla_hours = get_sla_hours(department, urgency_score)
    deadline = created_at + timedelta(hours=sla_hours)

    elapsed_hours = (ref_now - created_at).total_seconds() / 3600.0
    remaining_hours = (deadline - ref_now).total_seconds() / 3600.0

    if remaining_hours <= 0:
        status = "breached"
    elif remaining_hours <= 0.25 * sla_hours:
        status = "at-risk"
    else:
        status = "on-track"

    return {
        "sla_hours": sla_hours,
        "urgency_tier": urgency_tier(urgency_score),
        "deadline": deadline.strftime("%Y-%m-%d %H:%M"),
        "elapsed_hours": round(elapsed_hours, 1),
        "remaining_hours": round(remaining_hours, 1),
        "sla_status": status,
    }
