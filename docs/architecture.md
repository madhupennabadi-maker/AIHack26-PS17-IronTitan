# System Architecture — Citizen Grievance Classification & Smart Routing (PS-17)

All components run **100% locally on CPU** with zero paid APIs and automatic PII masking prior to storage or visualization.

## End-to-End Pipeline

```mermaid
flowchart TD
    A["Complaint Input<br/>(English / te-en Code-Mixed / Telugu)"] --> B["Preprocessing + PII Masking<br/>(Lowercase, Romanised Telugu Norm, Mask Phone/Email/Aadhaar/Name)"]
    B --> C["Multilingual Embeddings<br/>(paraphrase-multilingual-MiniLM-L12-v2 on CPU)"]

    C --> D1["Department & Sub-Category Classifier<br/>(Hierarchical LogisticRegression)"]
    C --> D2["Urgency Scorer (0-100)<br/>(Multilingual Lexicon + Dept Priority + Age)"]
    C --> D3["FAISS Duplicate Check<br/>(Cosine Similarity + Same Area + 24h Window)"]

    D1 --> E["Routing Decision + Top Key Phrases<br/>(TF-IDF x LR Feature Attribution)"]
    D2 --> E
    D3 --> E

    E --> F["Bilingual Acknowledgement<br/>(English + Telugu Script Templates)"]
    F --> G["SLA Tracker<br/>(On-Track / At-Risk / Breached)"]
    G --> H["Streamlit Dashboard<br/>(Submit | SLA Table | Analytics | Hotspot Map & Weekly Report)"]
```

## Rendered Diagram
![System Architecture](architecture.png)
