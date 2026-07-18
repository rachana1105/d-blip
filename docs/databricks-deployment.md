# Databricks Deployment Guide

## Prerequisites

- Databricks workspace with Unity Catalog and Model Serving enabled
- Databricks CLI ≥ 0.220 authenticated (`databricks auth login`)
- A UC catalog: `CREATE CATALOG IF NOT EXISTS dblip;` with schemas
  `raw`, `bronze`, `silver`, `gold`, `models`
- A Volume for landing data: `/Volumes/dblip/raw/landing/{images,reports}`

## Secrets

```bash
databricks secrets create-scope dblip
databricks secrets put-secret dblip serving-token
```

The FastAPI service reads `DATABRICKS_TOKEN` / `DBLIP_SERVING_ENDPOINT`
from environment; on Databricks Apps, wire them to the secret scope.

## Deploy pipelines and training jobs (Asset Bundle)

No Git required — `bundle deploy` uploads the local repo directly
(the `sync.exclude` block in `databricks.yml` keeps data, checkpoints,
and results out of the workspace). Or run everything at once with
`./scripts/bootstrap.sh`.

```bash
databricks bundle validate -t dev
databricks bundle deploy   -t dev
databricks bundle run dblip_lakehouse_pipeline -t dev
databricks bundle run dblip_training           -t dev
```

The lakehouse job runs Bronze → Silver → Gold as dependent tasks and is
scheduled nightly (02:00 IST); training runs on a single-node GPU
cluster (`g5.2xlarge`, ML GPU runtime).

## Register and serve

```bash
python -m dblip.training.register_model \
    --config configs/experiments/adapter_peft.yaml \
    --checkpoint checkpoints/adapter_peft/best.pt \
    --alias production

python databricks/deploy_serving.py \
    --model dblip.models.dblip_adapter --alias production
```

This creates/updates the `dblip-captioning` GPU serving endpoint with
scale-to-zero. Query it via the FastAPI gateway or directly:

```bash
curl -X POST "$DATABRICKS_HOST/serving-endpoints/dblip-captioning/invocations" \
     -H "Authorization: Bearer $DATABRICKS_TOKEN" \
     -d '{"dataframe_records": [{"image_base64": "..."}]}'
```

## Promotion workflow

1. Train → best checkpoint logged to MLflow.
2. `register_model` creates a new UC model version.
3. Validate the version (evaluation job) → move the `production` alias.
4. `deploy_serving.py` re-reads the alias and updates the endpoint —
   rollback is just moving the alias back.
