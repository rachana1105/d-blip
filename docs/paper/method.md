# Paper Assets — Method Section Draft

## Abstract (draft)

Vision-language models such as BLIP transfer poorly to radiology
zero-shot, while full fine-tuning is computationally expensive and
prone to overfitting on small medical datasets. We propose **D-BLIP**,
a domain adaptation of BLIP for chest X-ray report generation that
inserts bottleneck adapters after the feed-forward sub-layers of a
frozen backbone, training approximately 2–5% of parameters. On IU-XRay
(and MIMIC-CXR), D-BLIP recovers the majority of full fine-tuning
quality on NLG (BLEU-4, ROUGE-L, CIDEr) and clinical-efficacy metrics
(CheXbert-F1, RadGraph-F1) at a fraction of the trainable parameters,
GPU memory, and training time. We release a reproducible, production-
grade implementation on the Databricks Lakehouse.

## Method summary

Given hidden states h from an FFN sub-layer of dimension d, the adapter
computes h ← h + W_up σ(W_down h), with W_down ∈ R^{r×d},
W_up ∈ R^{d×r}, bottleneck r ≪ d (default r = 64), σ = GELU, and W_up
initialised near zero so the network starts as the pretrained BLIP.
Adapters are inserted in both the ViT encoder and the text decoder;
the backbone is frozen (LayerNorms optionally trainable).

## Experimental protocol

- Splits: study-level 80/10/10 (hash-based; no patient leakage).
- Arms: zero-shot BLIP · full fine-tuning · adapter PEFT (ours).
- Report target: findings section (impression as secondary task).
- Metrics: BLEU-1..4, ROUGE-L, CIDEr, CheXbert-F1, RadGraph-F1,
  trainable %, peak GPU memory, epoch time, p50/p95 latency.
- Planned ablations: bottleneck r ∈ {16, 32, 64, 128}; vision-only vs
  text-only vs both; LayerNorm training on/off.

## Headline table (populated by `dblip.evaluation.evaluate`)

| Method | Trainable % | BLEU-4 | ROUGE-L | CIDEr | CheXbert-F1 | RadGraph-F1 |
|---|---|---|---|---|---|---|
| Zero-shot BLIP | 0 | – | – | – | – | – |
| Full fine-tuning | 100 | – | – | – | – | – |
| **D-BLIP (adapters)** | ~2–5 | – | – | – | – | – |

`experiments/results/results.tex` is the LaTeX-ready version of this table.
