# Installation Guide

## Local development

```bash
git clone https://github.com/rachana1105/d-blip && cd d-blip
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,serving,frontend]"
pip install torch --index-url https://download.pytorch.org/whl/cu121   # or /cpu
pytest
```

Optional extras:

- `pip install -e ".[eval]"` — BLEU/ROUGE/CIDEr (pycocoevalcap)
- `pip install -e ".[databricks]"` — SDK + SQL connector for the
  Streamlit lakehouse pages and serving deployment
- CheXbert / RadGraph require their own clinical checkpoints; the
  evaluation code degrades gracefully when they are absent.

## Data

IU-XRay (public, Open-I): `python scripts/download_iu_xray.py` fetches
and stages ~7.4k PNGs + ~3.9k report XMLs into `data/raw/landing/`,
matching the layout the Bronze Auto Loader expects on a UC Volume.
Then `python scripts/run_local_pipeline.py` produces the Gold Parquet
locally (same validation/quarantine/split rules as the Spark jobs).
MIMIC-CXR requires PhysioNet credentialing; never commit any data.

## Environment variables

| Variable | Used by | Purpose |
|---|---|---|
| `DBLIP_SERVING_ENDPOINT` | FastAPI | Databricks serving invocation URL |
| `DATABRICKS_TOKEN` | FastAPI, SQL | auth |
| `DBLIP_API_URL` | Streamlit | FastAPI base URL |
| `DATABRICKS_SERVER_HOSTNAME` / `DATABRICKS_HTTP_PATH` | Streamlit | SQL Warehouse |
| `DBLIP_ENABLE_LOCAL_EXPLAIN` | FastAPI | enable in-process Grad-CAM |
| `DBLIP_CHECKPOINT` | FastAPI | local adapter checkpoint for /explain |
| `DBLIP_LOCAL_GOLD` | Streamlit | local Gold Parquet fallback |
