# Demo Narration Script (2:30 Minutes) — PS-17: Citizen Grievance Smart Routing

**Target Duration:** ~2 minutes 30 seconds  
**Setup before recording:** Activate `venv`, run `streamlit run app/app.py`, and keep browser zoomed cleanly to 100%.

---

### [0:00 – 0:25] Problem & Solution Overview
> "Hello judges! District grievance portals receive thousands of complaints daily—many in noisy, code-mixed Telugu-English like *'Maa street lo water supply ledu 3 days nunchi'*. Manual triage often routes these to the wrong department, adding days of delay, while urgent safety hazards wait behind routine requests and duplicate complaints flood the queue.
>
> We built an end-to-end, **CPU-only**, privacy-preserving AI Grievance Router for Kurnool district using `paraphrase-multilingual-MiniLM-L12-v2`, FAISS, and scikit-learn—with zero paid APIs."

---

### [0:25 – 1:10] Live Code-Mixed Complaint, PII Masking & Key-Phrase Routing
*(Action: On **Page 1 — Submit Complaint**, click **"Example: Telugu-English (Water)"** or type a custom complaint containing a name & phone number, e.g., `Maa street Gandhi Nagar lo water supply ledu 3 days nunchi, chala ibbandi ga undi. Contact Ramesh 9876543210`, select `Kurnool Urban`, and click **Classify, Score & Route Grievance**.)*

> "Let's submit a real-world code-mixed Telugu-English complaint that also contains a citizen's name and phone number.
>
> Immediately, our pipeline masks all PII—replacing the name and 10-digit mobile number with `[NAME_MASKED]` and `[PHONE_MASKED]` before anything is stored or shown on the dashboard.
>
> It classifies the grievance into **Water Supply → No Water Supply**, assigns an **Urgency Score**, and highlights the **exact top key phrases**—such as `water`, `supply`, `ledu`, and `days`—so officials know *why* it was routed there."

---

### [1:10 – 1:35] Bilingual Acknowledgement (English + Telugu)
*(Action: Scroll down to the side-by-side **English** and **Telugu** acknowledgement boxes.)*

> "Citizens receive an instant acknowledgement in **both English and native Telugu script**, complete with their ticket ID, assigned department, priority score, and exact SLA resolution deadline."

---

### [1:35 – 2:00] Duplicate Detection (FAISS Cosine Similarity)
*(Action: Submit a reworded complaint in the same area `Kurnool Urban`, e.g., `Gandhi Nagar taps completely dry for 3 days, send drinking water tanker asap`, and click **Classify, Score & Route Grievance**.)*

> "Now suppose another neighbor in `Kurnool Urban` reports the same issue with completely different English wording. Our FAISS cosine similarity check compares embeddings within the same area and 24-hour window, flags it as a **near-duplicate** of the previous ticket, and links it in the acknowledgement instead of creating redundant field dispatches."

---

### [2:00 – 2:30] SLA Dashboard, Analytics & Hotspot Map
*(Action: Switch to **Page 2 — SLA Dashboard**, filter by `breached` / `at-risk`, then briefly show **Page 3 — Analytics** and **Page 4 — Hotspot Map & Weekly Report** and click **Generate Weekly Report**.)*

> "On the **SLA Dashboard**, officials see live counts of **On-Track**, **At-Risk**, and **Breached** tickets sorted by urgency, with every complainant anonymized as `Complainant #...`.
>
> In **Analytics** and **Hotspot Map**, officials spot recurring mandal hotspots across Kurnool and can export an instant **Markdown or PDF Weekly Report** with one click. Thank you!"
