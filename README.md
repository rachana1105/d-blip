# D-BLIP — Domain-Adapted BLIP for Medical Image Captioning

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)
![Databricks](https://img.shields.io/badge/Databricks-Lakehouse-FF3621)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2)
![License](https://img.shields.io/badge/license-Apache--2.0-green)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen)

**Research contribution.** Domain adaptation of BLIP for chest X-ray report
generation using **bottleneck adapters** (Houlsby-style) inserted after the
FFN sub-layers of a **frozen** BLIP backbone — roughly **2–5% trainable
parameters** — evaluated against zero-shot BLIP and full fine-tuning on
MIMIC-CXR and IU-XRay.

**Engineering contribution.** A production-grade medical AI system on the
Databricks Lakehouse: Auto Loader ingestion, Bronze/Silver/Gold Delta tables
under Unity Catalog, configuration-driven distributed training, MLflow
tracking and Model Registry, Model Serving, a FastAPI gateway, and an
enterprise Streamlit application.

## Architecture

```mermaid
flowchart TD
    A[Raw X-rays + Reports<br/>UC Volume] -->|Auto Loader| B[(Bronze Delta)]
    B --> C[(Silver Delta<br/>parsed · validated · quarantined)]
    C --> D[(Gold Delta<br/>patient-level splits)]
    D --> E[Distributed Training<br/>DDP · AMP · checkpointing]
    E --> F[MLflow Tracking]
    F --> G[Model Registry<br/>Unity Catalog]
    G --> H[Model Serving Endpoint]
    H --> I[FastAPI Gateway]
    I --> J[Streamlit App]
```

## Method

Each transformer FFN block (ViT encoder and text decoder) is wrapped so its
output passes through a residual bottleneck adapter:

```
h ← h + W_up · GELU(W_down · h)        W_up initialised ≈ 0 (near-identity)
```

The backbone is frozen; only adapters (and optionally LayerNorms) train.
Three run modes share one codebase and are selected purely by config:

| Mode | Run mode key | Trainable params |
|---|---|---|
| Zero-shot BLIP | `zero_shot` | 0% |
| Full fine-tuning | `full_finetune` | 100% |
| **Adapter PEFT (ours)** | `adapter_peft` | ~2–5% |

## Implementation at a glance

~60 files across a configuration-driven training stack (AMP, DDP,
checkpoint/resume, MLflow), PySpark medallion pipelines with Auto Loader
and quality quarantine, an MLflow pyfunc → Unity Catalog Registry →
Model Serving path, a FastAPI gateway, a 6-page Streamlit app, and a
CI-tested suite of unit + integration tests (12 tests, ruff-clean).

## About this repository

This repository hosts the **documentation, architecture, and research
write-up** for D-BLIP. The full implementation (training code, Lakehouse
pipelines, serving stack, tests) is maintained privately — available on
request for review.

What's here:

- [Architecture Guide](docs/architecture.md) — system design, medallion
  tables, adapter insertion strategy, and key design decisions
- [Databricks Deployment Guide](docs/databricks-deployment.md) — Asset
  Bundles, Unity Catalog setup, Model Serving promotion workflow
- [API Reference](docs/api.md) · [Streamlit Guide](docs/streamlit.md) ·
  [Installation](docs/installation.md)
- [Paper Assets](docs/paper/method.md) — abstract draft, method,
  experimental protocol, planned ablations

## Evaluation

NLG: BLEU-1..4, ROUGE-L, CIDEr. Clinical: CheXbert-F1, RadGraph-F1.
Efficiency: trainable %, GPU memory, epoch time, p50/p95 latency.
`dblip.evaluation.tables.build_results_table` exports Markdown/LaTeX/CSV
tables ready for a paper.

## Roadmap

- [x] Grad-CAM explainability (module + API endpoint + Streamlit page)
- [x] MLflow pyfunc packaging, UC Model Registry, serving deployment script
- [ ] Feature Store integration for image embeddings
- [x] Evaluation runner → shared results table (CSV/Markdown/LaTeX)
- [x] Integration tests (config → dataset → train → checkpoint → resume)
- [x] CI (ruff + pytest) via GitHub Actions
- [ ] MIMIC-CXR full-scale runs + ablations over bottleneck dim

## Documentation

[Architecture](docs/architecture.md) ·
[Installation](docs/installation.md) ·
[Databricks Deployment](docs/databricks-deployment.md) ·
[API](docs/api.md) ·
[Streamlit](docs/streamlit.md) ·
[Paper Assets](docs/paper/method.md)

## License

Apache-2.0. MIMIC-CXR access requires a PhysioNet credentialed license;
no dataset content is redistributed here.
