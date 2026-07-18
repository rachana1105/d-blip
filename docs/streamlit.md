# Streamlit Application Guide

Run locally:

```bash
export DBLIP_API_URL=http://localhost:8000
streamlit run frontend/app.py
```

| Page | Purpose | Data source |
|---|---|---|
| Dashboard | project overview, lakehouse architecture, model info | static + API |
| Report Generation | upload X-ray → findings/impression, latency, download | FastAPI `/predict` |
| Dataset Explorer | search reports, split statistics | SQL Warehouse or local Parquet |
| Model Comparison | metric charts + parameter-efficiency frontier | `experiments/results/results.csv` |
| MLflow Dashboard | runs, training curves, registry aliases | MLflow tracking |
| Explainability | Grad-CAM overlay next to the original image | FastAPI `/explain` |
| Data Engineering | table counts, latest ingestion, quarantine report | SQL Warehouse |

Architecture rule: the app **never** imports model code — all inference
goes through FastAPI; all lakehouse reads go through the SQL Warehouse
connector (with a local Parquet fallback for development).
