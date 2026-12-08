"""Urgency scoring (0-100) combining multilingual lexicon, department priority, and age."""

from __future__ import annotations

from typing import Dict, List, Tuple

# Department base scores ensure Police & Safety and Health rank highest
DEPARTMENT_BASE_URGENCY: Dict[str, int] = {
    "Police & Safety": 58,
    "Health": 56,
    "Electricity": 44,
    "Water Supply": 42,
    "Sanitation & Waste": 38,
    "Roads & Transport": 34,
    "Education": 28,
    "Revenue": 24,
}

# Multilingual urgency lexicon: keyword -> boost points
URGENCY_LEXICON: Dict[str, int] = {
    # Critical safety & life hazards (English + Romanised Telugu + Telugu script)
    "fire": 36,
    "electrocution": 38,
    "current shock": 38,
    "spark": 30,
    "sparks": 30,
    "short circuit": 32,
    "mantalu": 34,
    "nippu": 34,
    "నిప్పురవ్వలు": 34,
    "షాక్": 38,
    "ప్రమాదం": 35,
    "accident": 34,
    "accidents": 32,
    "ambulance": 36,
    "108": 34,
    "అంబులెన్స్": 36,
    "critical": 30,
    "snakebite": 36,
    "pregnant": 28,
    "harassment": 32,
    "teasing": 30,
    "tease": 28,
    "ఆకతాయిలు": 30,
    "వేధిస్తున్నారు": 32,
    "snatching": 30,
    "burglary": 30,
    "theft": 24,
    "దొంగతనం": 26,
    "emergency": 28,
    "అత్యవసర": 28,
    "dangerous": 26,
    "danger": 26,
    "blast": 28,
    # Health & contamination
    "dengue": 32,
    "డెంగ్యూ": 32,
    "malaria": 28,
    "outbreak": 30,
    "hospital": 20,
    "ఆసుపత్రి": 20,
    "no doctor": 28,
    "doctor leru": 28,
    "డాక్టర్ లేరు": 28,
    "medicines": 18,
    "vaccine": 24,
    "contaminated": 28,
    "muriki neellu": 26,
    "కలుషిత": 28,
    "sewage": 22,
    "overflow": 20,
    "manhole": 24,
    # Essential utility loss & urgency cues
    "no water": 22,
    "water supply ledu": 24,
    "మంచినీటి": 20,
    "తాగునీరు": 20,
    "power cut": 16,
    "blackout": 20,
    "current ledu": 18,
    "కరెంట్ లేదు": 18,
    "transformer": 20,
    "pothole": 16,
    "potholes": 16,
    "urgent": 14,
    "tvaraga": 12,
    "వెంటనే": 14,
    "serious": 18,
    "sick": 18,
    "children": 10,
    "pillalu": 10,
}


def urgency_tier(score: int) -> str:
    """Map numeric 0-100 urgency score to SLA tier."""
    if score >= 85:
        return "critical"
    if score >= 70:
        return "high"
    if score >= 45:
        return "medium"
    return "low"


def score_urgency(
    text: str,
    department: str,
    age_hours: float = 0.0,
) -> Tuple[int, List[str]]:
    """Compute a 0-100 urgency score and return matched trigger keywords.

    Safety and Health issues receive the highest base priority and strongest
    lexicon boosts so life/health-threatening grievances always sort first.
    """
    lowered = (text or "").lower()
    base = DEPARTMENT_BASE_URGENCY.get(department, 30)

    matched: List[Tuple[str, int]] = []
    for phrase, weight in URGENCY_LEXICON.items():
        if phrase in lowered:
            matched.append((phrase, weight))

    # Sum top 3 non-overlapping keyword weights (with diminishing returns)
    matched.sort(key=lambda x: x[1], reverse=True)
    lex_boost = 0.0
    for idx, (_, weight) in enumerate(matched[:4]):
        lex_boost += weight * (1.0 if idx == 0 else 0.45 if idx == 1 else 0.25)

    # Complaint age adds up to +12 points (0.25 pts/hour capped at 48h)
    age_boost = min(max(age_hours, 0.0) * 0.25, 12.0)

    raw_score = base + lex_boost + age_boost
    final_score = int(max(5, min(100, round(raw_score))))
    triggers = [phrase for phrase, _ in matched[:4]]
    return final_score, triggers
