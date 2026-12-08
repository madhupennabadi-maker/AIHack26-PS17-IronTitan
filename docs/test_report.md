# Evaluation & Test Report — Citizen Grievance Classification & Smart Routing (PS-17)

All numbers below were produced by running [`notebooks/train_and_evaluate.ipynb`](file:///d:/AiHack/notebooks/train_and_evaluate.ipynb) on CPU against the 3,000-row Kurnool District dataset (`2,400` train / `600` held-out stratified test split) and recorded in [`eval_metrics.json`](file:///d:/AiHack/models/eval_metrics.json).

---

## 1. Baseline vs. Our Model (Held-Out Test Set, N = 600)

| Metric | Random / Manual Routing | Baseline (`TF-IDF + LR` / Exact Match) | Our Model (`MiniLM + Char-SVD + LR` / FAISS) |
|---|---:|---:|---:|
| **Department Macro-F1** | ~0.125 (random) | **1.0000** | **0.9967** |
| **Department Accuracy** | ~12.5% | 100.00% | 99.67% (598/600) |
| **Sub-Category Macro-F1 (32 classes)** | ~0.031 (random) | **1.0000** | **0.9933** |
| **Sub-Category Accuracy** | ~3.1% | 100.00% | 99.33% |
| **Duplicate Detection Precision** | — | 0.2857 | **0.4818** |
| **Duplicate Detection Recall** | — | 0.0235 | **0.8154** |
| **Duplicate Detection F1** | — | 0.0435 | **0.6057** |
| **Simulated Avg Resolution Time (+48h misroute penalty)** | **75.55 h** | **33.79 h** | **33.95 h** |

> **Key Takeaway:** Compared to random/manual triage (`75.55 h`), automated routing cuts average simulated resolution time by **41.60 hours** (`33.95 h`). While `TF-IDF + LR` memorizes recurring template n-grams in synthetic data (`1.0000` on classification), it fails catastrophically on paraphrased duplicate detection (**2.35% recall**, **0.0435 F1**). Our FAISS semantic similarity detector (`threshold = 0.76`, same mandal, 24h window) achieves **81.54% recall** and **0.6057 F1** (~14x higher than exact matching).

---

## 2. Per-Language Breakdown (English vs. Code-Mixed vs. Telugu Script)

| Language | Test Count | Baseline Dept F1 | Our Dept F1 | Baseline Sub-Cat F1 | Our Sub-Cat F1 |
|---|---:|---:|---:|---:|---:|
| **English (`en`)** | 246 | 1.0000 | **1.0000** | 1.0000 | **1.0000** |
| **Code-Mixed (`te-en`)** | 241 | 1.0000 | **1.0000** | 1.0000 | **1.0000** |
| **Telugu Script (`te`)** | 113 | 1.0000 | **0.9776** | 1.0000 | **0.9423** |

*Note on Telugu Script (`te`) Improvement:* Because `paraphrase-multilingual-MiniLM-L12-v2`'s pre-trained SentencePiece vocabulary does not natively cover the Telugu Unicode block (`\u0C00-\u0C7F`), pure MiniLM embeddings initially achieved `0.6658` Dept F1 on `te`. Augmenting MiniLM embeddings with L2-normalized character n-gram (`3–5`) TF-IDF + `TruncatedSVD(128)` features raised Telugu script Dept F1 from `0.6658` to **`0.9776`** (`0.9967` overall).

---

## 3. Confusion Matrix (Test Set, N = 600)

![Department Confusion Matrix](confusion_matrix.png)

---

## 4. Error Analysis

1. **Cross-Department Semantic Overlap (2/600 errors):**
   - `KNL-3699` (`te`, true: `Roads & Transport`, predicted: `Sanitation & Waste`): *"Ward 4 లో రోడ్డుపై నీరు నిలవకుండా కాలువ పూడిక తీయండి."* ("Clear drain silt so water does not stagnate on the road") — genuinely spans both drain desilting (Sanitation) and road waterlogging (Roads).
   - `KNL-1972` (`te`, true: `Electricity`, predicted: `Roads & Transport`): *"విద్యుత్ తీగలు తెగి రోడ్డుపై పడ్డాయి (Atmakur RTC Colony), కరెంట్ షాక్ ప్రమాదం ఉంది."* ("Electric wires snapped and fell on the road") — mentions road obstruction alongside live electric wires.
2. **Duplicate Precision vs. Recall Trade-off (`0.4818` precision / `0.8154` recall):**
   - False positives occur when two independent complaints about the *same* sub-category in the *same* mandal within 24 hours share similar phrasing/templates. Raising the similarity threshold to `0.82–0.85` trades recall for higher precision if officials want stricter auto-merging.
3. **Model Footprint (CPU-Only):**
   - `models/dept_classifier.joblib`: **5.161 MB**
   - `models/subcat_classifier.joblib`: **0.124 MB**
   - `models/baseline_tfidf.joblib`: **0.987 MB**
   - All saved `.joblib` files are well under the 100 MB limit.
