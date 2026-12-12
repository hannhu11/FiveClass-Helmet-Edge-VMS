# Kaggle Notebooks, Dataset Preparation, and Reproducibility Guide

This guide documents all 16 public Kaggle notebooks, the raw dataset source, the deployed weight export procedure, and the local verification commands associated with the study:

> **Structural Re-Parameterization, Spatial Coordinate Encoding, and Color-Preserving Five-Class Safety Helmet Detection for Real-Time Edge Surveillance**  
> Repository: https://github.com/hannhu11/FiveClass-Helmet-Edge-VMS

---

## 1. Public Benchmark Dataset

- **Dataset:** GDUT-HWD (Guangdong University of Technology Hardhat Wearing Dataset), introduced by J. Wu et al., *Automation in Construction*, vol. 106, 2019, DOI: `10.1016/j.autcon.2019.102894`.
- **Official Source Repository:** https://github.com/wujixiu/Helmet-Detection
- **Deduplicated Five-Class Protocol:**
  - Classes (`0..4`): `blue`, `white`, `yellow`, `red`, `none` (bare head / violation).
  - Pixel-level SHA-256 deduplication removes `6` exact cross-split duplicates from `trainval` while leaving all `1,587` official test images untouched: `3,168` clean images total (`1,265` train / `316` validation / `1,587` official test; `18,849` bounding boxes total, `9,574` test boxes).
  - Offline color-preserving Albumentations HardAug (`hsv_h = 0.0`, `hsv_s = 0.0`) expands the `1,265`-image training split to `2,530` images (`15,004` bounding boxes after `min_visibility = 0.20` filtering).

---

## 2. Public Kaggle Notebooks (16 Five-Class GDUT-HWD Notebooks)

Archived copies of all 16 `.ipynb` files and their exported CSV/JSON outputs are stored inside `notebooks/gdut_official_kaggle/` and `notebooks/sandbox_backbone_comparison/`.

| # | Stage / Experiment | Public Kaggle URL |
|---:|---|---|
| 1 | Data Preparation & RGB Pixel Deduplication (`3,174 -> 3,168`) | https://www.kaggle.com/code/nvthanh2004/gdut-dataset-preparation |
| 2 | Stage 1 Pretraining: Stock YOLOv8s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture1 |
| 3 | Stage 1 Pretraining: Stock YOLO11s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture2 |
| 4 | Stage 2 Reference Evaluation: A0 (Stage 1 Reference) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a0 |
| 5 | Stage 2 Training: A1 (Color-Safe HardAug + Mixup) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a1 |
| 6 | Stage 2 Training: A2 (+ CoordConv Stem) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a2 |
| 7 | Stage 2 Training: A3 (+ Stride-2 RepConv: 7x YOLO11s / 7x YOLOv8s) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a3 |
| 8 | Stage 2 Training: A4 (+ Focal-EIoU Loss) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a4 |
| 9 | Stage 2 Training: A5 (+ BiFormerBlockLite at P5) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a5 |
| 10 | Stage 2 Training: A6 (Full Architecture: CoordConv + 6x RepConv + BiFormer + Focal-EIoU) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a6 |
| 11 | Official Test Evaluation (All 14 Checkpoints, 1,587 Test Images) | https://www.kaggle.com/code/nvthanh2004/gdut-final-test-evaluation |
| 12 | Stage 1 Pretraining: Stock YOLO11n (Warm-Start for Baseline B1) | https://www.kaggle.com/code/nvthanh2004/gdut-stage1-yolo11n-for-dcrcf |
| 13 | Reproduced Baseline B2: YOLOv8s-DWR-ASPP-NWD | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolov8-dwr-aspp-nwd-stage1-finetune |
| 14 | Reproduced Baseline B1: YOLO11n-DCRCF | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolo11-dcrcf-stage1-finetune |
| 15 | Unified Protocol Comparator (B1 & B2 vs. Proposed A6) | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-and-a6-stage1-protocol-comparison |
| 16 | Six-Generation Stage 1 Stock Backbone Screening (`YOLOv8s` through `YOLO26s`) | https://www.kaggle.com/code/tundng111/sandbox-gdut-v2-stage1-latest-backbones |

---

## 3. Exporting the Fused Deployment Checkpoint

Binary `.pt` checkpoints are excluded from Git tracking to keep repository history lightweight. To recreate the standalone fused deployment checkpoint `rep_yolo11s_gdut_a6_deploy.pt` (`9,487,583` RepConv-fused parameters; `9,476,783` after Conv-BN folding):

1. Download `runs/gdut_A6_yolo11s/weights/best.pt` from Kaggle Notebook #10 (`nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a6`).
2. Run the standalone structural re-parameterization export script:

```bash
python scripts/export_gdut_a6_deploy.py
```

3. Point `MODEL_PATH` in `.env` to the exported `.pt` file before launching `scripts/run_local_dashboard.py` or `docker-compose.enterprise.yml`.

---

## 4. Verification & Reproducibility Commands

```bash
# 1. Bytecode compilation check
python -m compileall -q src tests scripts custom_ablation_modules.py

# 2. Weightless unit and API integration tests (CPU-safe)
CUDA_VISIBLE_DEVICES=-1 MODEL_PATH=ci_stub_missing.pt python -m pytest tests -q

# 3. Docker Compose configuration validation
docker compose -f docker-compose.edge-simulation.yml config -q
docker compose -f docker-compose.enterprise.yml config -q
```
