"""End-to-end grievance routing orchestrator."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from src.acknowledgement import generate_acknowledgement
from src.classifier import MultilingualGrievanceClassifier, encode_texts
from src.config import MODELS_DIR
from src.duplicates import DuplicateDetector
from src.pii_mask import mask_pii_text
from src.sla import compute_sla_status
from src.urgency import score_urgency


class GrievanceRouter:
    """Combines preprocessing, PII masking, classification, urgency, duplicates, SLA, and ack."""

    def __init__(
        self,
        classifier: MultilingualGrievanceClassifier,
        duplicate_detector: Optional[DuplicateDetector] = None,
    ) -> None:
        self.classifier = classifier
        self.duplicate_detector = duplicate_detector

    @classmethod
    def from_saved_models(
        cls,
        dept_path: Optional[str] = None,
        sub_path: Optional[str] = None,
        duplicate_detector: Optional[DuplicateDetector] = None,
    ) -> "GrievanceRouter":
        d_path = str(dept_path or (MODELS_DIR / "dept_classifier.joblib"))
        s_path = str(sub_path or (MODELS_DIR / "subcat_classifier.joblib"))
        clf = MultilingualGrievanceClassifier.load(d_path, s_path)
        return cls(classifier=clf, duplicate_detector=duplicate_detector)

    def route(
        self,
        text: str,
        area: str = "Kurnool Urban",
        ticket_id: str = "KNL-NEW",
        timestamp: Optional[datetime] = None,
        age_hours: float = 0.0,
        add_to_index: bool = False,
    ) -> Dict[str, object]:
        """Classify, score urgency, check duplicates, compute SLA, and build acknowledgements."""
        created_at = timestamp or datetime.now()
        masked_text = mask_pii_text(text)

        emb = encode_texts([masked_text])
        hybrid_emb = self.classifier.combine_features(emb, [masked_text], fit_char=False)
        dept_preds, sub_preds, confs = self.classifier.predict_from_embeddings(hybrid_emb)
        department = str(dept_preds[0])
        sub_category = str(sub_preds[0])
        confidence = float(confs[0])

        urgency, urgency_triggers = score_urgency(
            masked_text, department=department, age_hours=age_hours
        )
        key_phrases = self.classifier.explain_phrases(
            masked_text, predicted_dept=department, top_k=5
        )
        # Merge any urgency trigger phrases missing from TF-IDF explanation
        combined_phrases: List[str] = list(key_phrases)
        for trig in urgency_triggers:
            if trig not in combined_phrases and len(combined_phrases) < 6:
                combined_phrases.append(trig)

        duplicate_of: Optional[str] = None
        duplicate_sim: float = 0.0
        if self.duplicate_detector is not None:
            duplicate_of, duplicate_sim = self.duplicate_detector.find_duplicate(
                hybrid_emb[0], area=area, timestamp=created_at, exclude_id=ticket_id
            )
            if add_to_index:
                self.duplicate_detector.add(
                    hybrid_emb[0], complaint_id=ticket_id, area=area, timestamp=created_at
                )

        sla_info = compute_sla_status(
            created_at=created_at,
            department=department,
            urgency_score=urgency,
        )

        acks = generate_acknowledgement(
            ticket_id=ticket_id,
            department=department,
            sub_category=sub_category,
            sla_hours=int(sla_info["sla_hours"]),
            deadline=str(sla_info["deadline"]),
            urgency_score=urgency,
            area=area,
            duplicate_of=duplicate_of,
        )

        return {
            "ticket_id": ticket_id,
            "area": area,
            "masked_text": masked_text,
            "department": department,
            "sub_category": sub_category,
            "confidence": round(confidence, 4),
            "urgency": urgency,
            "urgency_tier": sla_info["urgency_tier"],
            "key_phrases": combined_phrases,
            "duplicate_of": duplicate_of,
            "duplicate_similarity": round(duplicate_sim, 4),
            "sla_hours": sla_info["sla_hours"],
            "sla_deadline": sla_info["deadline"],
            "sla_status": sla_info["sla_status"],
            "ack_en": acks["en"],
            "ack_te": acks["te"],
        }
