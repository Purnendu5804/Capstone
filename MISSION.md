# Frozen Mission Rule

This document defines the immutable ground-truth mission rule used to generate
`results/reference_labels.csv` for all real Sentinel-2 experiments (`E1–E4`).

## Target Question
Identify Sentinel-2 tiles containing **built-up / human infrastructure** for
priority downlink under constrained onboard compute and bandwidth budgets.

## Heavy Reference Model
- Architecture: Public pretrained **EuroSAT** 10-class land-cover classifier loaded
  from Hugging Face via `transformers` (`AutoImageProcessor` +
  `AutoModelForImageClassification`) running on CPU.
- Input preprocessing: Sentinel-2 L2A 10 m bands mapped to RGB (`B04`, `B03`, `B02`),
  reflectance-scaled with `np.clip(band / 3000.0, 0.0, 1.0) * 255.0` cast to `uint8`.
- Exact checkpoint ID is recorded in `results/reference_labels.csv` metadata and in
  the experiment report.

## Value Rule ($V$)
Let $p_c$ be the softmax probability assigned by the EuroSAT model to class $c$.

$$P_{\text{built-up}} = P(\text{Residential}) + P(\text{Industrial}) + P(\text{Highway})$$

A tile is labeled **valuable** ($V = 1$) if and only if:

$$P_{\text{built-up}} \ge 0.60$$

Otherwise, the tile is labeled **not valuable** ($V = 0$).

## Split Discipline
All learned scorers (`S3`) are trained and evaluated using strict **scene-level**
splits (`data/scene_splits.json`: 7 train, 2 val, 3 test) and/or `GroupKFold` by
`scene_id`. No tile from a test scene may ever appear in training.
