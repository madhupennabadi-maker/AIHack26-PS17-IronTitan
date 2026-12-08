"""Text preprocessing for noisy, short, and code-mixed Telugu-English grievances."""

from __future__ import annotations

import re
from typing import Dict

from src.pii_mask import mask_pii_text

# Common Romanised Telugu spelling variants and citizen SMS abbreviations
ROMANISED_TELUGU_MAP: Dict[str, str] = {
    "ledhu": "ledu",
    "leedhu": "ledu",
    "raavatledu": "ravatam ledu",
    "raavatam": "ravatam",
    "raaledu": "raledu",
    "nundi": "nunchi",
    "nunchii": "nunchi",
    "ostundi": "vastundi",
    "osthundi": "vastundi",
    "ostunnayi": "vastunnayi",
    "osthunnayi": "vastunnayi",
    "vasthundi": "vastundi",
    "vasthunnayi": "vastunnayi",
    "chaala": "chala",
    "ibbandhi": "ibbandi",
    "twaraga": "tvaraga",
    "cheyyandi": "cheyandi",
    "cheyadam": "cheyadam",
    "cheyyadam": "cheyadam",
    "ekada": "ekkada",
    "neeru": "neellu",
    "nallalu": "tap water nallalu",
    "watr": "water",
    "drnking": "drinking",
    "wrking": "working",
    "hosp": "hospital",
    "govt": "government",
    "elec": "electricity",
    "pls": "please",
    "plz": "please",
    "imdtly": "immediately",
    "asap": "urgent",
    "dhomalu": "mosquitoes dhomalu",
    "gunta": "pothole gunta",
    "gunthalu": "potholes gunthalu",
    "chetta": "garbage chetta",
    "kampu": "bad smell kampu",
    "dongatanalu": "theft dongatanalu",
}

# Keep English letters, digits, Telugu Unicode block (\u0C00-\u0C7F), and basic punctuation
_NOISE_RE = re.compile(r"[^\w\s\u0C00-\u0C7F.,!?/-]", flags=re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_telugu_roman(text: str) -> str:
    """Normalize common Romanised Telugu spelling variations and SMS shorthand."""
    tokens = text.split()
    normalized = []
    for tok in tokens:
        stripped = tok.strip(".,!?()[]{}\"'")
        replacement = ROMANISED_TELUGU_MAP.get(stripped)
        if replacement:
            normalized.append(tok.replace(stripped, replacement))
        else:
            normalized.append(tok)
    return " ".join(normalized)


def strip_noise(text: str) -> str:
    """Remove emojis and stray special characters while preserving Telugu script."""
    cleaned = _NOISE_RE.sub(" ", text)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def preprocess_text(text: str, mask_pii: bool = False) -> str:
    """Lowercase, optionally mask PII, normalize Romanised Telugu, and strip noise."""
    if not isinstance(text, str):
        return ""
    out = text.strip()
    if mask_pii:
        out = mask_pii_text(out)
    out = out.lower()
    out = strip_noise(out)
    out = normalize_telugu_roman(out)
    return _MULTI_SPACE_RE.sub(" ", out).strip()
