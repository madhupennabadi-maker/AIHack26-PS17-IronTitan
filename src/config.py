"""Central configuration and constants for the Grievance Routing System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
DOCS_DIR: Path = ROOT_DIR / "docs"

DEFAULT_DATASET_PATH: Path = DATA_DIR / "grievances.csv"
SAMPLE_DATASET_PATH: Path = DATA_DIR / "sample.csv"

EMBEDDING_MODEL_NAME: str = "paraphrase-multilingual-MiniLM-L12-v2"

USE_INDICTRANS2: bool = os.getenv("USE_INDICTRANS2", "false").lower() == "true"

DEPARTMENTS: List[str] = [
    "Water Supply",
    "Electricity",
    "Roads & Transport",
    "Sanitation & Waste",
    "Health",
    "Police & Safety",
    "Revenue",
    "Education",
]

DEPARTMENT_TELUGU: Dict[str, str] = {
    "Water Supply": "నీటి సరఫరా శాఖ",
    "Electricity": "విద్యుత్ శాఖ",
    "Roads & Transport": "రోడ్లు మరియు రవాణా శాఖ",
    "Sanitation & Waste": "పారిశుద్ధ్య మరియు వ్యర్థాల శాఖ",
    "Health": "వైద్య మరియు ఆరోగ్య శాఖ",
    "Police & Safety": "పోలీసు మరియు భద్రతా శాఖ",
    "Revenue": "రెవెన్యూ శాఖ",
    "Education": "విద్యా శాఖ",
}

# SLA hours by (department, urgency_tier)
# Tiers: critical (>=85), high (70-84), medium (45-69), low (<45)
SLA_HOURS_MATRIX: Dict[str, Dict[str, int]] = {
    "Police & Safety": {"critical": 4, "high": 8, "medium": 24, "low": 48},
    "Health": {"critical": 4, "high": 10, "medium": 24, "low": 48},
    "Electricity": {"critical": 6, "high": 12, "medium": 36, "low": 72},
    "Water Supply": {"critical": 8, "high": 16, "medium": 36, "low": 72},
    "Sanitation & Waste": {"critical": 12, "high": 24, "medium": 48, "low": 72},
    "Roads & Transport": {"critical": 12, "high": 24, "medium": 48, "low": 96},
    "Education": {"critical": 24, "high": 48, "medium": 72, "low": 120},
    "Revenue": {"critical": 24, "high": 48, "medium": 72, "low": 120},
}

DEFAULT_DUPLICATE_THRESHOLD: float = 0.76
DEFAULT_DUPLICATE_WINDOW_HOURS: int = 24
REROUTE_DELAY_HOURS: float = 48.0

# Approximate Kurnool district mandal/town coordinates for Hotspot Map
KURNOOL_AREA_COORDS: Dict[str, Tuple[float, float]] = {
    "Kurnool Urban": (15.8281, 78.0373),
    "Adoni": (15.6279, 77.2750),
    "Nandyal": (15.4786, 78.4836),
    "Yemmiganur": (15.7684, 77.4820),
    "Dhone": (15.3958, 77.8726),
    "Nandikotkur": (15.8594, 78.2673),
    "Allagadda": (15.1342, 78.5105),
    "Atmakur": (15.8794, 78.5831),
    "Alur": (15.3886, 77.2286),
    "Kodumur": (15.6987, 77.7753),
    "Pattikonda": (15.4021, 77.5082),
    "Mantralayam": (15.9410, 77.4250),
    "Gudur": (15.8027, 77.8482),
    "Bethamcherla": (15.4517, 78.1489),
    "Banaganapalle": (15.3177, 78.2279),
    "Kallur": (15.8022, 78.0211),
}
