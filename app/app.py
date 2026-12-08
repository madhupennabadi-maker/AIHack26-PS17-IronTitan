"""Streamlit dashboard for Citizen Grievance Classification & Smart Routing (PS-17)."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import MultilingualGrievanceClassifier, encode_texts
from src.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_DUPLICATE_THRESHOLD,
    DEFAULT_DUPLICATE_WINDOW_HOURS,
    DEPARTMENTS,
    KURNOOL_AREA_COORDS,
    MODELS_DIR,
    SAMPLE_DATASET_PATH,
)
from src.duplicates import DuplicateDetector
from src.pii_mask import mask_dataframe
from src.routing import GrievanceRouter
from src.sla import compute_sla_status
from src.urgency import urgency_tier

st.set_page_config(
    page_title="Kurnool Smart Grievance Router (PS-17)",
    page_icon="🏛️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading multilingual routing models & FAISS index...")
def load_router_and_data():
    """Load saved classifiers, mask dataset PII, compute SLA statuses, and build FAISS index."""
    data_path = DEFAULT_DATASET_PATH if DEFAULT_DATASET_PATH.exists() else SAMPLE_DATASET_PATH
    raw_df = pd.read_csv(data_path)
    raw_df["duplicate_group_id"] = raw_df["duplicate_group_id"].fillna("")

    # Mask all personal details before putting records in dashboard state
    safe_df = mask_dataframe(raw_df)

    # Anchor SLA reference clock near latest timestamp so demo shows on-track, at-risk, and breached
    parsed_ts = pd.to_datetime(safe_df["timestamp"])
    ref_now = parsed_ts.max().to_pydatetime() + timedelta(hours=2)

    sla_records = [
        compute_sla_status(
            created_at=ts.to_pydatetime(),
            department=dept,
            urgency_score=int(urg),
            now=ref_now,
        )
        for ts, dept, urg in zip(parsed_ts, safe_df["department"], safe_df["true_urgency"])
    ]
    sla_df = pd.DataFrame(sla_records)
    safe_df = pd.concat([safe_df.reset_index(drop=True), sla_df], axis=1)
    safe_df["urgency"] = safe_df["true_urgency"].astype(int)

    dept_model_path = MODELS_DIR / "dept_classifier.joblib"
    sub_model_path = MODELS_DIR / "subcat_classifier.joblib"
    if not dept_model_path.exists() or not sub_model_path.exists():
        st.error(
            "Trained model files not found in `models/`. "
            "Run `notebooks/train_and_evaluate.ipynb` first."
        )
        st.stop()

    clf = MultilingualGrievanceClassifier.load(str(dept_model_path), str(sub_model_path))

    # Build FAISS duplicate detector on recent 600 masked complaints for fast CPU startup
    recent_df = safe_df.tail(600).reset_index(drop=True)
    emb = encode_texts(recent_df["text"].tolist(), batch_size=64, show_progress=False)
    hybrid_emb = clf.combine_features(emb, recent_df["text"].tolist(), fit_char=False)
    detector = DuplicateDetector(
        threshold=DEFAULT_DUPLICATE_THRESHOLD,
        window_hours=DEFAULT_DUPLICATE_WINDOW_HOURS,
    ).fit(
        embeddings=hybrid_emb,
        complaint_ids=recent_df["complaint_id"].tolist(),
        areas=recent_df["area"].tolist(),
        timestamps=recent_df["timestamp"].tolist(),
    )

    router = GrievanceRouter(classifier=clf, duplicate_detector=detector)
    return router, safe_df, ref_now


def build_weekly_markdown_report(df: pd.DataFrame) -> str:
    """Create a concise Markdown weekly summary report for district officials."""
    total = len(df)
    status_counts = df["sla_status"].value_counts().to_dict()
    dept_counts = df["department"].value_counts()
    top_areas = df["area"].value_counts().head(5)
    dup_count = int((df["duplicate_group_id"].astype(str) != "").sum())
    crit_count = int((df["urgency"] >= 85).sum())

    lines: List[str] = [
        "# Kurnool District Weekly Grievance Intelligence Report",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- **Total Complaints Analyzed:** {total}",
        f"- **Critical Urgency (>=85):** {crit_count}",
        f"- **Near-Duplicate Complaints Clustered:** {dup_count}",
        "",
        "## SLA Compliance Summary",
        f"- **On-Track:** {status_counts.get('on-track', 0)}",
        f"- **At-Risk:** {status_counts.get('at-risk', 0)}",
        f"- **Breached:** {status_counts.get('breached', 0)}",
        "",
        "## Department Workload",
    ]
    for dept, cnt in dept_counts.items():
        lines.append(f"- **{dept}:** {cnt}")

    lines.append("")
    lines.append("## Top 5 Hotspot Mandals / Areas")
    for area, cnt in top_areas.items():
        top_sub = df[df["area"] == area]["sub_category"].mode().iloc[0]
        lines.append(f"- **{area}:** {cnt} complaints (top issue: {top_sub})")

    return "\n".join(lines)


def build_weekly_pdf_bytes(md_text: str) -> bytes:
    """Render the weekly report into a clean PDF using fpdf2."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 10, "Kurnool District Weekly Grievance Report")
    pdf.ln(2)

    pdf.set_font("Helvetica", size=10)
    for raw_line in md_text.splitlines():
        line = raw_line.replace("**", "").replace("# ", "").replace("## ", "")
        if not line.strip():
            pdf.ln(3)
            continue
        # Ensure Latin-1 compatibility for core PDF font
        safe_line = line.encode("latin-1", errors="replace").decode("latin-1")
        pdf.set_x(pdf.l_margin)
        if raw_line.startswith("## "):
            pdf.set_font("Helvetica", "B", 11)
            pdf.multi_cell(pdf.epw, 7, safe_line)
            pdf.set_font("Helvetica", size=10)
        elif not raw_line.startswith("# "):
            pdf.multi_cell(pdf.epw, 6, safe_line)
    return bytes(pdf.output())


def main() -> None:
    router, base_df, ref_now = load_router_and_data()

    if "complaints_df" not in st.session_state:
        st.session_state["complaints_df"] = base_df.copy()
    if "next_seq" not in st.session_state:
        st.session_state["next_seq"] = len(base_df) + 1001

    df = st.session_state["complaints_df"]

    st.sidebar.title("🏛️ Kurnool Grievance AI")
    st.sidebar.caption("PS-17 | CPU-Only Multilingual Smart Routing")
    page = st.sidebar.radio(
        "Navigation",
        [
            "1. Submit Complaint",
            "2. SLA Dashboard",
            "3. Analytics",
            "4. Hotspot Map & Weekly Report",
        ],
    )
    st.sidebar.divider()
    st.sidebar.info("PII Protection Active: Names, phones, emails & Aadhaar-like IDs are automatically masked.")

    # ------------------------------------------------------------------
    # PAGE 1: SUBMIT COMPLAINT
    # ------------------------------------------------------------------
    if page == "1. Submit Complaint":
        st.title("Submit Citizen Grievance")
        st.write(
            "Enter a complaint in **English**, **Romanised Telugu-English (code-mixed)**, "
            "or **Telugu script**. Personal details are automatically masked before routing."
        )

        col_ex1, col_ex2, col_ex3 = st.columns(3)
        if col_ex1.button("Example: Telugu-English (Water)"):
            st.session_state["draft_text"] = (
                "Maa street Gandhi Nagar lo water supply ledu 3 days nunchi, "
                "chala ibbandi ga undi. Contact Ramesh 9876543210"
            )
            st.session_state["draft_area"] = "Kurnool Urban"
        if col_ex2.button("Example: Safety / Electricity"):
            st.session_state["draft_text"] = (
                "Main Bazar electric pole daggara sparks vastunnayi, current shock danger urgent!"
            )
            st.session_state["draft_area"] = "Nandyal"
        if col_ex3.button("Example: Telugu Script (Health)"):
            st.session_state["draft_text"] = (
                "ప్రభుత్వ ఆసుపత్రిలో డాక్టర్ లేరు, డెంగ్యూ జ్వరం కేసులు పెరుగుతున్నాయి. వెంటనే స్పందించండి."
            )
            st.session_state["draft_area"] = "Adoni"

        areas = sorted(KURNOOL_AREA_COORDS.keys())
        default_area = st.session_state.get("draft_area", "Kurnool Urban")
        area_idx = areas.index(default_area) if default_area in areas else 0

        with st.form("complaint_form"):
            selected_area = st.selectbox("Mandal / Area (Kurnool District)", areas, index=area_idx)
            complaint_text = st.text_area(
                "Complaint Description",
                value=st.session_state.get("draft_text", ""),
                height=120,
                placeholder="e.g., Maa street lo water supply ledu 3 days nunchi...",
            )
            submitted = st.form_submit_button("Classify, Score & Route Grievance", type="primary")

        if submitted:
            if not complaint_text.strip():
                st.warning("Please enter a complaint description.")
            else:
                ticket_id = f"KNL-{st.session_state['next_seq']}"
                st.session_state["next_seq"] += 1

                # Use ref_now so live submissions participate in the same time window as recent complaints
                result = router.route(
                    text=complaint_text,
                    area=selected_area,
                    ticket_id=ticket_id,
                    timestamp=ref_now,
                    add_to_index=True,
                )

                # Append masked record to live SLA table
                new_row = {
                    "complaint_id": ticket_id,
                    "text": result["masked_text"],
                    "language": "live",
                    "department": result["department"],
                    "sub_category": result["sub_category"],
                    "area": selected_area,
                    "timestamp": ref_now.strftime("%Y-%m-%d %H:%M:%S"),
                    "true_urgency": result["urgency"],
                    "urgency": result["urgency"],
                    "duplicate_group_id": result["duplicate_of"] or "",
                    "complainant_label": f"Complainant #{st.session_state['next_seq']}",
                    "sla_hours": result["sla_hours"],
                    "urgency_tier": result["urgency_tier"],
                    "deadline": result["sla_deadline"],
                    "elapsed_hours": 0.0,
                    "remaining_hours": float(result["sla_hours"]),
                    "sla_status": result["sla_status"],
                }
                st.session_state["complaints_df"] = pd.concat(
                    [st.session_state["complaints_df"], pd.DataFrame([new_row])],
                    ignore_index=True,
                )

                st.success(f"Routed Ticket **{ticket_id}** (PII masked automatically)")
                if result["duplicate_of"]:
                    st.warning(
                        f"⚠️ **Potential Duplicate Detected:** Similar complaint **{result['duplicate_of']}** "
                        f"in **{selected_area}** (cosine similarity: `{result['duplicate_similarity']:.2f}`)."
                    )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Department", result["department"], f"Conf: {result['confidence']:.0%}")
                m2.metric("Sub-category", result["sub_category"])
                m3.metric("Urgency Score", f"{result['urgency']} / 100", str(result["urgency_tier"]).upper())
                m4.metric("SLA Deadline", f"{result['sla_hours']}h", result["sla_deadline"])

                st.markdown("**Key Phrases Explaining Routing Decision:**")
                phrase_badges = "  ".join([f"`{p}`" for p in result["key_phrases"]])
                st.markdown(phrase_badges)

                st.markdown("**Masked Text Stored (PII Removed):**")
                st.code(result["masked_text"], language="text")

                ack_col1, ack_col2 = st.columns(2)
                with ack_col1:
                    st.subheader("English Acknowledgement")
                    st.info(result["ack_en"])
                with ack_col2:
                    st.subheader("Telugu Acknowledgement (తెలుగు)")
                    st.info(result["ack_te"])

    # ------------------------------------------------------------------
    # PAGE 2: SLA DASHBOARD
    # ------------------------------------------------------------------
    elif page == "2. SLA Dashboard":
        st.title("Open Grievances & SLA Tracker")

        counts = df["sla_status"].value_counts().to_dict()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Open Complaints", len(df))
        c2.metric("On-Track", counts.get("on-track", 0))
        c3.metric("At-Risk (<=25% SLA left)", counts.get("at-risk", 0))
        c4.metric("Breached", counts.get("breached", 0))

        f1, f2, f3 = st.columns(3)
        dept_filter = f1.multiselect("Filter by Department", sorted(df["department"].unique()))
        tier_filter = f2.multiselect("Filter by Urgency Tier", ["critical", "high", "medium", "low"])
        status_filter = f3.multiselect("Filter by SLA Status", ["breached", "at-risk", "on-track"])

        filtered = df.copy()
        if dept_filter:
            filtered = filtered[filtered["department"].isin(dept_filter)]
        if tier_filter:
            filtered = filtered[filtered["urgency_tier"].isin(tier_filter)]
        if status_filter:
            filtered = filtered[filtered["sla_status"].isin(status_filter)]

        filtered = filtered.sort_values(["urgency", "remaining_hours"], ascending=[False, True])

        display_cols = [
            "complaint_id",
            "complainant_label",
            "area",
            "department",
            "sub_category",
            "urgency",
            "urgency_tier",
            "sla_status",
            "sla_hours",
            "remaining_hours",
            "deadline",
            "text",
        ]
        st.dataframe(filtered[display_cols].head(250), use_container_width=True, height=520)

    # ------------------------------------------------------------------
    # PAGE 3: ANALYTICS
    # ------------------------------------------------------------------
    elif page == "3. Analytics":
        st.title("Grievance Analytics & Trends")

        col1, col2 = st.columns(2)
        with col1:
            dept_counts = df["department"].value_counts().reset_index()
            dept_counts.columns = ["department", "count"]
            fig_dept = px.bar(
                dept_counts,
                x="department",
                y="count",
                color="department",
                title="Complaints by Department",
            )
            fig_dept.update_layout(showlegend=False)
            st.plotly_chart(fig_dept, use_container_width=True)

        with col2:
            area_counts = df["area"].value_counts().reset_index()
            area_counts.columns = ["area", "count"]
            fig_area = px.bar(
                area_counts,
                x="count",
                y="area",
                orientation="h",
                title="Complaints by Kurnool Mandal / Area",
            )
            st.plotly_chart(fig_area, use_container_width=True)

        trend_df = df.copy()
        trend_df["date"] = pd.to_datetime(trend_df["timestamp"]).dt.date
        daily = trend_df.groupby(["date", "language"]).size().reset_index(name="complaints")
        fig_trend = px.line(
            daily,
            x="date",
            y="complaints",
            color="language",
            title="Daily Grievance Volume Trend by Language",
            markers=True,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 4: HOTSPOT MAP & WEEKLY REPORT (STRETCH)
    # ------------------------------------------------------------------
    else:
        st.title("Area Hotspot Map & Official Weekly Report")

        agg = (
            df.groupby("area")
            .agg(
                total_complaints=("complaint_id", "count"),
                avg_urgency=("urgency", "mean"),
                breached=("sla_status", lambda s: int((s == "breached").sum())),
                top_issue=("sub_category", lambda s: s.mode().iloc[0]),
            )
            .reset_index()
        )
        agg["lat"] = agg["area"].map(lambda a: KURNOOL_AREA_COORDS.get(a, (15.8281, 78.0373))[0])
        agg["lon"] = agg["area"].map(lambda a: KURNOOL_AREA_COORDS.get(a, (15.8281, 78.0373))[1])
        agg["avg_urgency"] = agg["avg_urgency"].round(1)

        fig_map = px.scatter_mapbox(
            agg,
            lat="lat",
            lon="lon",
            size="total_complaints",
            color="avg_urgency",
            hover_name="area",
            hover_data=["total_complaints", "breached", "top_issue"],
            color_continuous_scale="YlOrRd",
            zoom=7.8,
            height=460,
            mapbox_style="open-street-map",
            title="Kurnool District Grievance Hotspots (Bubble Size = Volume, Color = Avg Urgency)",
        )
        st.plotly_chart(fig_map, use_container_width=True)

        st.subheader("Mandal Hotspot Breakdown")
        st.dataframe(
            agg.sort_values("total_complaints", ascending=False).drop(columns=["lat", "lon"]),
            use_container_width=True,
        )

        st.divider()
        st.subheader("Weekly Auto-Generated Report for District Officials")
        if st.button("Generate Weekly Report", type="primary"):
            md_report = build_weekly_markdown_report(df)
            st.session_state["weekly_md"] = md_report
            try:
                st.session_state["weekly_pdf"] = build_weekly_pdf_bytes(md_report)
            except Exception as exc:
                st.session_state["weekly_pdf"] = None
                st.warning(f"PDF generation unavailable ({exc}); Markdown report ready.")

        if "weekly_md" in st.session_state:
            st.markdown(st.session_state["weekly_md"])
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Markdown Report (.md)",
                data=st.session_state["weekly_md"],
                file_name="kurnool_weekly_grievance_report.md",
                mime="text/markdown",
            )
            if st.session_state.get("weekly_pdf"):
                dl2.download_button(
                    "Download PDF Report (.pdf)",
                    data=st.session_state["weekly_pdf"],
                    file_name="kurnool_weekly_grievance_report.pdf",
                    mime="application/pdf",
                )


if __name__ == "__main__":
    main()
