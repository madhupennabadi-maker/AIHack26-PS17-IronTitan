# Citizen Grievance Classification & Smart Routing (AIHack26 — PS-17)

**Repository:** `AIHack26-PS17-[TEAM_NAME]`  
**Problem Statement:** PS-17 — Citizen Grievance Classification & Smart Routing  
**Team:** `[TEAM_NAME]` | **College:** `[COLLEGE_NAME]`  
- **Team Lead:** `[NAME, ROLL NO]`  
- **Members:** `[NAME, ROLL NO]`, `[NAME, ROLL NO]`, `[NAME, ROLL NO]`

---

## Solution Overview

District grievance portals receive thousands of noisy English, code-mixed Telugu-English (`te-en`), and Telugu script complaints daily.
Our system automatically masks personal details (PII), encodes complaints using CPU-only `paraphrase-multilingual-MiniLM-L12-v2` + character n-gram SVD features, and classifies both **department (8)** and **sub-category (32)**.
A multilingual urgency scorer prioritizes safety and health hazards (`0–100`), while a FAISS cosine-similarity index detects near-duplicate complaints within the same mandal and 24-hour window.
Every routing decision outputs **top explanatory key phrases**, instant **English + Telugu acknowledgements** with SLA deadlines, and feeds a live **SLA, Analytics, and Hotspot Map dashboard**.
Everything installs and runs 100% locally on a standard CPU laptop with zero GPUs and zero paid APIs.

---

## Features Mapped to Requirements

| Requirement | Implementation | Module |
|---|---|---|
| **Department & Sub-Category Classification** | Hierarchical `LogisticRegression` on `paraphrase-multilingual-MiniLM-L12-v2` + char-SVD embeddings (`8` depts, `32` sub-categories) | [`src/classifier.py`](file:///d:/AiHack/src/classifier.py) |
| **Urgency Scoring (0–100)** | Multilingual safety/health lexicon (EN + Romanised TE + Telugu script) + department priority + complaint age | [`src/urgency.py`](file:///d:/AiHack/src/urgency.py) |
| **Duplicate Detection** | FAISS `IndexFlatIP` cosine similarity + same Kurnool area + 24h time window (`threshold = 0.76`) | [`src/duplicates.py`](file:///d:/AiHack/src/duplicates.py) |
| **Bilingual Acknowledgement (EN + TE)** | Instant English & Telugu script templates with Ticket ID, department, urgency, and SLA deadline (optional `USE_INDICTRANS2` flag) | [`src/acknowledgement.py`](file:///d:/AiHack/src/acknowledgement.py) |
| **SLA Tracking Dashboard** | Live counts and filters for `on-track`, `at-risk`, and `breached` complaints | [`src/sla.py`](file:///d:/AiHack/src/sla.py), [`app/app.py`](file:///d:/AiHack/app/app.py) |
| **Code-Mixed Telugu-English Support** | Romanised Telugu spelling normalization (`ledhu->ledu`, `nundi->nunchi`, `ostundi->vastundi`) + Telugu Unicode preservation | [`src/preprocess.py`](file:///d:/AiHack/src/preprocess.py) |
| **Explainable Routing** | Top contributing n-gram key phrases extracted via TF-IDF × LogisticRegression feature weights + urgency triggers | [`src/routing.py`](file:///d:/AiHack/src/routing.py) |
| **PII Protection** | Regex + entity masking of names, phones, emails, door numbers, and 12-digit Aadhaar-like IDs (`Complainant #1001`) | [`src/pii_mask.py`](file:///d:/AiHack/src/pii_mask.py) |
| **Stretch: Hotspot Map & Weekly Report** | Kurnool mandal bubble map + one-click Markdown & PDF weekly official report | [`app/app.py`](file:///d:/AiHack/app/app.py) |

---

## System Architecture

![System Architecture](docs/architecture.png)

See [`docs/architecture.md`](file:///d:/AiHack/docs/architecture.md) for the interactive Mermaid specification.

---

## Dataset

See [`data/README.md`](file:///d:/AiHack/data/README.md) for full schema, licensing, and regeneration instructions.
- **Primary Multilingual Dataset:** `data/grievances.csv` (`3,000` simulated Kurnool district grievances across `en`, `te-en`, and `te`, with ~10% near-duplicates and synthetic PII) and `data/sample.csv` (`200` rows).
- **Optional English Benchmark:** [`data/download_data.py`](file:///d:/AiHack/data/download_data.py) fetches a public subset from the CFPB Consumer Complaint Database (gracefully skips if offline).

---

## Evaluation Results (Held-Out Test Set, N = 600)

Full details and confusion matrix are in [`docs/test_report.md`](file:///d:/AiHack/docs/test_report.md).

| Metric | Random / Manual | Baseline (`TF-IDF + LR` / Exact Match) | Our Model (`MiniLM + Char-SVD + LR` / FAISS) |
|---|---:|---:|---:|
| **Department Macro-F1** | ~0.125 | 1.0000 | **0.9967** |
| **Sub-Category Macro-F1** | ~0.031 | 1.0000 | **0.9933** |
| **Duplicate Precision / Recall / F1** | — | 0.2857 / 0.0235 / 0.0435 | **0.4818 / 0.8154 / 0.6057** |
| **Simulated Avg Resolution Time (+48h misroute penalty)** | **75.55 h** | 33.79 h | **33.95 h** |

**Per-Language Department Macro-F1 (Our Model):** English (`en`): `1.0000` | Code-Mixed (`te-en`): `1.0000` | Telugu Script (`te`): `0.9776`

---

## Setup & Run Steps (CPU Only)

```bash
# 1. Clone the repository
git clone https://github.com/[ORG_OR_USER]/AIHack26-PS17-[TEAM_NAME].git
cd AIHack26-PS17-[TEAM_NAME]

# 2. Create and activate virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 3. Install exact pinned CPU-only dependencies
pip install -r requirements.txt

# 4. Generate dataset (3,000 rows + 200-row sample.csv)
python data/generate_telugu_english.py --n 3000 --seed 42

# 5. Train & evaluate models (outputs models/*.joblib < 6 MB each)
jupyter nbconvert --to notebook --execute --inplace notebooks/train_and_evaluate.ipynb

# 6. Run unit tests
pytest tests/ -v

# 7. Launch Streamlit dashboard
streamlit run app/app.py
```

---

## Folder Structure

```text
├── app/
│   └── app.py                      # 4-page Streamlit dashboard
├── data/
│   ├── README.md                   # Dataset documentation & schema
│   ├── download_data.py            # Optional CFPB English benchmark downloader
│   ├── generate_telugu_english.py  # Reproducible 3,000-row EN/te-en/TE generator
│   ├── grievances.csv              # Generated dataset (3,000 rows)
│   └── sample.csv                  # 200-row sample dataset
├── docs/
│   ├── architecture.md             # Mermaid architecture spec
│   ├── architecture.png            # Rendered architecture diagram
│   ├── confusion_matrix.png        # Test-set confusion matrix
│   ├── demo_script.md              # 2-3 minute demo narration script
│   ├── pitch_deck.pdf              # 5-slide hackathon pitch deck
│   ├── submission_email.md         # Final submission email draft
│   ├── test_report.md              # Benchmark comparison & error analysis
│   └── screenshots/                # Dashboard screenshots (replace placeholders)
├── models/
│   ├── baseline_tfidf.joblib       # Baseline TF-IDF + LR (~1.0 MB)
│   ├── dept_classifier.joblib      # Main department classifier + explainer (~5.2 MB)
│   ├── subcat_classifier.joblib    # Hierarchical sub-category classifier (~0.1 MB)
│   └── eval_metrics.json           # Observed test metrics JSON
├── notebooks/
│   └── train_and_evaluate.ipynb    # Training, evaluation, and model export
├── src/
│   ├── acknowledgement.py          # English + Telugu script templates
│   ├── classifier.py               # MiniLM + Char-SVD + LR & TF-IDF baseline
│   ├── config.py                   # SLA matrix, coordinates, constants
│   ├── duplicates.py               # FAISS cosine duplicate detector
│   ├── pii_mask.py                 # Regex + entity PII masking
│   ├── preprocess.py               # Romanised Telugu & noise normalization
│   ├── routing.py                  # End-to-end GrievanceRouter orchestrator
│   ├── sla.py                      # SLA deadline & status computation
│   └── urgency.py                  # Safety/health-first 0-100 urgency scorer
├── tests/
│   └── test_pipeline.py            # Pytest suite (PII, urgency, duplicates)
├── .env.example
├── .gitignore
└── requirements.txt                # Exact pinned CPU-only versions
```

---

## Screenshots

Placeholder directory: [`docs/screenshots/`](file:///d:/AiHack/docs/screenshots/README.md) (capture live screenshots from `streamlit run app/app.py` and replace):
- `docs/screenshots/01_submit_complaint.png` — Code-mixed grievance routing, key phrases, PII masking, duplicate alert & bilingual acknowledgements
- `docs/screenshots/02_sla_dashboard.png` — Open tickets SLA tracker (masked PII)
- `docs/screenshots/03_analytics.png` — Department, area, and daily language trend charts
- `docs/screenshots/04_hotspot_weekly_report.png` — Kurnool mandal hotspot map & weekly report generator

---

## Demo & Pitch Deck

- **Demo Video (2–3 min):** `[DEMO_VIDEO_LINK_PLACEHOLDER]` (narration script in [`docs/demo_script.md`](file:///d:/AiHack/docs/demo_script.md))
- **Pitch Deck (5 slides):** [`docs/pitch_deck.pdf`](file:///d:/AiHack/docs/pitch_deck.pdf)

---

## Limitations & Future Work

- **Synthetic Training Corpus:** Evaluated on simulated Kurnool grievances; real deployment requires fine-tuning on anonymized historical district grievance logs (with human-in-the-loop re-routing feedback).
- **Duplicate Precision vs. Recall:** Similarity threshold (`0.76`) favors high recall (`81.5%`) over strict precision (`48.2%`) when multiple residents use short template-like descriptions; configurable per department.
- **Voice & Live Translation:** Future extensions include Telugu ASR (voice-to-text) for citizen helplines and enabling the optional IndicTrans2 model (`USE_INDICTRANS2=true`) for free-form official replies.
