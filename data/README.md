# Datasets

This directory contains the simulated Kurnool District multilingual grievance dataset (primary dataset) and a downloader for a public English benchmark subset.

## 1. Kurnool District Telugu-English Grievance Dataset (`grievances.csv` & `sample.csv`)

- **Name:** Kurnool Citizen Grievance Dataset (Simulated)
- **Source / Generator:** [`generate_telugu_english.py`](file:///d:/AiHack/data/generate_telugu_english.py) (fixed seed `42`)
- **Licence:** MIT (synthetic data created for AI Internal Hackathon 2026 — PS-17)
- **Size:** 3,000 rows in `grievances.csv`; 200-row subset in [`sample.csv`](file:///d:/AiHack/data/sample.csv)
- **Languages:** English (`en` ~40%), code-mixed Romanised Telugu-English (`te-en` ~40%), Telugu script (`te` ~20%), with realistic typos, abbreviations, emojis, and ~10% near-duplicate complaints.
- **Departments (8 departments, 4 sub-categories each):**
  - `Water Supply`, `Electricity`, `Roads & Transport`, `Sanitation & Waste`, `Health`, `Police & Safety`, `Revenue`, `Education`

### Columns
| Column | Description |
|---|---|
| `complaint_id` | Sequential ticket ID (`KNL-1001` … `KNL-4000`) |
| `text` | Raw citizen complaint text (with noise and ~23% synthetic PII) |
| `language` | Language tag: `en`, `te-en`, or `te` |
| `department` | Ground-truth department (8 classes) |
| `sub_category` | Ground-truth sub-category (32 classes) |
| `area` | Kurnool district mandal/municipality (16 areas) |
| `timestamp` | Complaint submission timestamp (`YYYY-MM-DD HH:MM:SS`) |
| `true_urgency` | Simulated ground-truth urgency score (`0–100`) |
| `duplicate_group_id` | Cluster ID (`DUP-XXXX`) for near-duplicate groups, empty if unique |
| `fake_name` | Synthetic complainant name (never displayed unmasked on dashboard) |
| `fake_phone` | Synthetic 10-digit phone number (never displayed unmasked on dashboard) |

### Regenerate
```bash
python data/generate_telugu_english.py --n 3000 --seed 42
```

---

## 2. CFPB Consumer Complaint Database Subset (`cfpb_sample.csv`, optional English benchmark)

- **Name:** Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database
- **Source Link:** https://www.consumerfinance.gov/data-research/consumer-complaints/
- **API Endpoint:** `https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/`
- **Licence:** Public Domain (U.S. Government Work / CC0)
- **Columns:** `complaint_id`, `text`, `product`, `sub_product`, `issue`, `state`, `date_received`

### Download
```bash
python data/download_data.py --limit 500
```
If offline or rate-limited, `download_data.py` logs a warning and exits cleanly without interrupting the main pipeline.
