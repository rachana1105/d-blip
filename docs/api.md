# API Documentation

Base URL: `http://localhost:8000` (or your deployment).
Interactive docs: `/docs` (Swagger) and `/redoc`.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | liveness probe → `{"status": "ok"}` |
| GET | `/version` | API version |
| GET | `/model-info` | backbone, method, serving target |
| GET | `/models` | available run modes |
| GET | `/metrics` | request count, p50 latency |
| POST | `/predict` | multipart image → findings, impression, latency |
| POST | `/explain` | multipart image → caption + Grad-CAM overlay (PNG b64) |

## POST /predict

```bash
curl -F "file=@xray.png" http://localhost:8000/predict
```

```json
{
  "findings": "the lungs are clear without focal consolidation...",
  "impression": "no acute cardiopulmonary abnormality.",
  "latency_ms": 412.7,
  "model_name": "dblip_adapter"
}
```

Errors: `503` if no serving endpoint configured, `502` if the serving
endpoint fails.

## POST /explain

Requires `DBLIP_ENABLE_LOCAL_EXPLAIN=1` (gradients are unavailable
through Model Serving). Returns the generated caption and a base64 PNG
of the Grad-CAM overlay.
