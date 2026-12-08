"""Download a public subset of the CFPB Consumer Complaint Database as an English benchmark.

Handles offline/network failures gracefully without crashing the pipeline.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List

import pandas as pd
import requests

CFPB_API_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"


def download_cfpb_subset(limit: int = 1000, out_path: str = os.path.join("data", "cfpb_sample.csv")) -> bool:
    """Fetch `limit` complaints with narratives from the public CFPB API."""
    params = {
        "size": limit,
        "has_narrative": "true",
        "sort": "created_date_desc",
    }
    try:
        resp = requests.get(CFPB_API_URL, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        hits = payload.get("hits", {}).get("hits", [])
        if not hits:
            print("CFPB API returned 0 records.")
            return False

        rows: List[Dict[str, object]] = []
        for h in hits:
            src = h.get("_source", {})
            narrative = (src.get("complaint_what_happened") or "").strip()
            if not narrative:
                continue
            rows.append(
                {
                    "complaint_id": src.get("complaint_id", ""),
                    "text": narrative,
                    "product": src.get("product", ""),
                    "sub_product": src.get("sub_product", ""),
                    "issue": src.get("issue", ""),
                    "state": src.get("state", ""),
                    "date_received": src.get("date_received", ""),
                }
            )

        if not rows:
            print("No complaint narratives parsed from CFPB response.")
            return False

        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False, encoding="utf-8")
        print(f"Downloaded {len(df)} CFPB English benchmark complaints -> {out_path}")
        return True
    except requests.RequestException as exc:
        print(
            f"[WARN] Could not reach CFPB API ({exc}). "
            "Skipping optional English benchmark download; local dataset works offline."
        )
        return False
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[WARN] Unexpected error while downloading CFPB data: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CFPB Consumer Complaint subset.")
    parser.add_argument("--limit", type=int, default=500, help="Number of records to fetch")
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join("data", "cfpb_sample.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()
    download_cfpb_subset(limit=args.limit, out_path=args.out)


if __name__ == "__main__":
    main()
