"""Department and sub-category classifiers (Multilingual Embeddings + LR & TF-IDF baseline)."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from src.config import EMBEDDING_MODEL_NAME
from src.preprocess import preprocess_text


@lru_cache(maxsize=2)
def load_embedder(model_name: str = EMBEDDING_MODEL_NAME):
    """Load and cache the CPU SentenceTransformer model (offline-cache first)."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device="cpu")


def encode_texts(
    texts: Sequence[str],
    model_name: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 64,
    show_progress: bool = False,
) -> np.ndarray:
    """Preprocess and encode texts into L2-normalized float32 embeddings."""
    cleaned = [preprocess_text(t) for t in texts]
    embedder = load_embedder(model_name)
    emb = embedder.encode(
        cleaned,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return np.asarray(emb, dtype=np.float32)


class BaselineTfidfClassifier:
    """Baseline classifier using word+bigram TF-IDF and Logistic Regression."""

    def __init__(self, max_features: int = 15000) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
            token_pattern=r"(?u)[a-zA-Z0-9_\u0C00-\u0C7F]{2,}",
        )
        self.dept_clf = LogisticRegression(
            max_iter=1000, C=2.0, class_weight="balanced", random_state=42
        )
        self.sub_clf = LogisticRegression(
            max_iter=1000, C=2.0, class_weight="balanced", random_state=42
        )

    def fit(
        self,
        texts: Sequence[str],
        departments: Sequence[str],
        sub_categories: Sequence[str],
    ) -> "BaselineTfidfClassifier":
        cleaned = [preprocess_text(t) for t in texts]
        X = self.vectorizer.fit_transform(cleaned)
        self.dept_clf.fit(X, list(departments))
        self.sub_clf.fit(X, list(sub_categories))
        return self

    def predict(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cleaned = [preprocess_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned)
        dept_preds = self.dept_clf.predict(X)
        dept_probs = self.dept_clf.predict_proba(X).max(axis=1)
        sub_preds = self.sub_clf.predict(X)
        return dept_preds, sub_preds, dept_probs

    def explain_phrases(
        self,
        text: str,
        predicted_dept: Optional[str] = None,
        top_k: int = 5,
    ) -> List[str]:
        """Return the top contributing n-grams from TF-IDF * LR weights for `predicted_dept`."""
        cleaned = preprocess_text(text)
        X = self.vectorizer.transform([cleaned])
        feature_names = self.vectorizer.get_feature_names_out()

        if predicted_dept is None or predicted_dept not in list(self.dept_clf.classes_):
            dept_idx = int(np.argmax(self.dept_clf.predict_proba(X)[0]))
        else:
            dept_idx = list(self.dept_clf.classes_).index(predicted_dept)

        row = X.toarray()[0]
        nonzero_idx = np.where(row > 0)[0]
        if len(nonzero_idx) == 0:
            return [tok for tok in cleaned.split()[:top_k] if len(tok) > 1]

        weights = self.dept_clf.coef_[dept_idx, nonzero_idx] * row[nonzero_idx]
        order = np.argsort(weights)[::-1]
        phrases: List[str] = []
        for pos in order:
            if weights[pos] <= 0 and phrases:
                break
            phrases.append(str(feature_names[nonzero_idx[pos]]))
            if len(phrases) >= top_k:
                break
        return phrases or [str(feature_names[nonzero_idx[order[0]]])]


class MultilingualGrievanceClassifier:
    """Primary classifier: multilingual sentence embeddings + char-SVD + Logistic Regression."""

    def __init__(self, embedding_model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.embedding_model_name = embedding_model_name
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=20000,
            sublinear_tf=True,
        )
        self.char_svd = TruncatedSVD(n_components=128, random_state=42)
        self.dept_clf = LogisticRegression(
            max_iter=1000, C=4.0, class_weight="balanced", random_state=42
        )
        self.sub_clf = LogisticRegression(
            max_iter=1000, C=4.0, class_weight="balanced", random_state=42
        )
        # Lightweight lexical explainer fitted on the same training set
        self.explainer = BaselineTfidfClassifier(max_features=12000)

    def combine_features(
        self, embeddings: np.ndarray, texts: Sequence[str], fit_char: bool = False
    ) -> np.ndarray:
        """Combine MiniLM embeddings with L2-normalized char n-gram SVD for Telugu script."""
        cleaned = [preprocess_text(t) for t in texts]
        if fit_char:
            char_tfidf = self.char_vec.fit_transform(cleaned)
            char_proj = normalize(self.char_svd.fit_transform(char_tfidf))
        else:
            char_tfidf = self.char_vec.transform(cleaned)
            char_proj = normalize(self.char_svd.transform(char_tfidf))
        combined = np.hstack([embeddings, char_proj.astype(np.float32)])
        return normalize(combined).astype(np.float32)

    def fit_from_embeddings(
        self,
        embeddings: np.ndarray,
        texts: Sequence[str],
        departments: Sequence[str],
        sub_categories: Sequence[str],
    ) -> "MultilingualGrievanceClassifier":
        """Train department, sub-category, and key-phrase explainer models."""
        X_hybrid = self.combine_features(embeddings, texts, fit_char=True)
        self.dept_clf.fit(X_hybrid, list(departments))
        dept_probs = self.dept_clf.predict_proba(X_hybrid)
        sub_features = np.hstack([X_hybrid, dept_probs])
        self.sub_clf.fit(sub_features, list(sub_categories))
        self.explainer.fit(texts, departments, sub_categories)
        return self

    def predict_from_embeddings(
        self, embeddings: np.ndarray, texts: Optional[Sequence[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict department, sub-category, and confidence from embeddings (+ optional texts)."""
        X_hybrid = (
            self.combine_features(embeddings, texts, fit_char=False)
            if texts is not None
            else embeddings
        )
        dept_probs_matrix = self.dept_clf.predict_proba(X_hybrid)
        dept_indices = np.argmax(dept_probs_matrix, axis=1)
        dept_preds = self.dept_clf.classes_[dept_indices]
        dept_conf = dept_probs_matrix[np.arange(len(X_hybrid)), dept_indices]

        sub_features = np.hstack([X_hybrid, dept_probs_matrix])
        sub_preds = self.sub_clf.predict(sub_features)
        return dept_preds, sub_preds, dept_conf

    def predict(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode raw texts on CPU and predict department, sub-category, and confidence."""
        emb = encode_texts(texts, model_name=self.embedding_model_name)
        return self.predict_from_embeddings(emb, texts=texts)

    def explain_phrases(
        self, text: str, predicted_dept: str, top_k: int = 5
    ) -> List[str]:
        """Extract top key phrases explaining why the complaint was routed to `predicted_dept`."""
        return self.explainer.explain_phrases(text, predicted_dept=predicted_dept, top_k=top_k)

    def save(self, dept_path: str, sub_path: str) -> None:
        """Persist department and sub-category models separately so each stays < 100 MB."""
        dept_bundle: Dict[str, object] = {
            "embedding_model_name": self.embedding_model_name,
            "char_vec": self.char_vec,
            "char_svd": self.char_svd,
            "dept_clf": self.dept_clf,
            "explainer": self.explainer,
        }
        sub_bundle: Dict[str, object] = {
            "embedding_model_name": self.embedding_model_name,
            "sub_clf": self.sub_clf,
        }
        joblib.dump(dept_bundle, dept_path, compress=3)
        joblib.dump(sub_bundle, sub_path, compress=3)

    @classmethod
    def load(cls, dept_path: str, sub_path: str) -> "MultilingualGrievanceClassifier":
        """Load saved department and sub-category joblib artifacts."""
        dept_bundle = joblib.load(dept_path)
        sub_bundle = joblib.load(sub_path)
        model = cls(embedding_model_name=dept_bundle["embedding_model_name"])
        model.char_vec = dept_bundle["char_vec"]
        model.char_svd = dept_bundle["char_svd"]
        model.dept_clf = dept_bundle["dept_clf"]
        model.explainer = dept_bundle["explainer"]
        model.sub_clf = sub_bundle["sub_clf"]
        return model
