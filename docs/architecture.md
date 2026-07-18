# D-BLIP Architecture Guide

## System overview

D-BLIP is organized as four planes that share one configuration system:

1. **Data plane** — Lakehouse medallion pipeline (Auto Loader → Bronze →
   Silver → Gold Delta tables under Unity Catalog).
2. **Training plane** — configuration-driven PyTorch training with AMP,
   DDP, checkpoint/resume, and MLflow tracking.
3. **Serving plane** — MLflow pyfunc → UC Model Registry → Databricks
   Model Serving → FastAPI gateway.
4. **Experience plane** — Streamlit application (6 pages) that talks only
   to the FastAPI gateway and the SQL Warehouse, never to model code.

```mermaid
flowchart LR
    subgraph Data plane
        A[UC Volume] -->|Auto Loader| B[(Bronze)] --> C[(Silver)] --> D[(Gold)]
    end
    subgraph Training plane
        D --> E[Trainer<br/>AMP · DDP · resume] --> F[MLflow]
    end
    subgraph Serving plane
        F --> G[UC Model Registry] --> H[Model Serving] --> I[FastAPI]
    end
    I --> J[Streamlit]
```

## Data plane

| Layer | Table | Guarantees |
|---|---|---|
| Bronze | `dblip.bronze.raw_images`, `raw_reports` | append-only, full ingestion metadata, exactly-once via Auto Loader checkpoints |
| Silver | `dblip.silver.image_report_pairs` | parsed sections, validated images, deduplicated; failures land in `silver.quarantine` with a reason |
| Gold | `dblip.gold.captioning_dataset` | deterministic **study-level** 80/10/10 splits via `xxhash64(study_id)` — no patient leakage between splits |

The Gold table is additionally exported to Parquet so training and local
development read one identical snapshot.

## Model plane

The proposed method wraps every FFN sub-layer (ViT encoder `mlp` blocks
and text decoder `output` blocks) in an `AdapterWrappedModule`:

```
h ← FFN(h)
h ← h + W_up · GELU(W_down · h)     # bottleneck adapter, W_up ≈ 0 at init
```

Freezing policy: everything except adapters (and optionally LayerNorms)
has `requires_grad=False`. All three experimental arms — zero-shot,
full fine-tuning, adapter PEFT — are produced by one factory
(`build_model`) so the comparison differs *only* in the training regime.

## Key design decisions

- **Near-identity adapter init** preserves the pretrained BLIP behavior
  at step 0, stabilizing early training on small medical datasets.
- **Wrapper-based insertion** (vs. patching HF source) survives
  `transformers` upgrades and works across heterogeneous FFN classes.
- **Alias-based promotion** (`@production`) decouples deployment from
  version numbers; serving redeploys read the alias, not a hard-coded
  version.
- **Gradient-requiring explainability runs in the API process**, not in
  Model Serving, because serving endpoints are inference-only.
- **Quarantine over drop**: Silver-layer quality failures are queryable,
  making data quality observable on the Data Engineering page.
