# Structural Re-Parameterization, Spatial Coordinate Encoding, and Color-Preserving Five-Class Safety Helmet Detection for Real-Time Edge Surveillance

Official reproducibility repository for the FPT University Student Research Competition (SRC Fall 2026) paper:

> **Structural Re-Parameterization, Spatial Coordinate Encoding, and Color-Preserving Five-Class Safety Helmet Detection for Real-Time Edge Surveillance**  
> Han Nhu Nguyen, Van Thanh Nguyen, Pham Tuan Dung Tran, and Ha Anh Vu  
> *Department of Artificial Intelligence, FPT University, Ho Chi Minh City, Vietnam*  
> Repository: https://github.com/hannhu11/FiveClass-Helmet-Edge-VMS

This repository archives the frozen five-class GDUT-HWD training and evaluation notebooks, raw experimental logs, edge profiling benchmarks, automated unit tests, and the deployable six-microservice **AEGIS-CCTV Edge VMS** stack.

---

## 1. Key Experimental Summary (GDUT-HWD Five-Class Benchmark)

All models are evaluated on the deduplicated GDUT-HWD corpus (`3,168` clean images after removing `6` RGB pixel-identical cross-split duplicates from `trainval`; `1,265` train / `316` val / `1,587` untouched official test images with `9,574` test boxes across `blue`, `white`, `yellow`, `red`, and `none`).

### 1.1. Unified Five-Class Baseline Comparison (Official Test, 1,587 Images, Tesla T4 FP32)

| Model | Backbone | Deploy Params (Fused) | Test P (%) | Test R (%) | Test mAP@50 (%) | Test mAP@50-95 (%) | Macro-F1 (%) | T4 FP32 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B1: YOLO11n-DCRCF | YOLO11n | 6,796,045 | 90.17 | 76.48 | 84.85 | 54.77 | 82.68 | 11.048 |
| B2: YOLOv8s-DWR-ASPP-NWD | YOLOv8s | 16,275,615 | 89.58 | 81.85 | 87.51 | 56.59 | 85.50 | 22.396 |
| Proposed A6 (YOLOv8s) | YOLOv8s | 12,177,727 | 90.32 | 82.63 | 88.37 | 57.37 | 86.20 | 18.641 |
| **Proposed A6 (YOLO11s)** | **YOLO11s** | **9,476,783** | **90.19** | **84.28** | **88.94** | **58.08** | **87.08** | **15.207** |

Relative to the reproduced literature baselines under an identical Stage 1 warm-start protocol, `A6 (YOLO11s)` improves test `mAP@50` by `+4.09 pp` over B1 and `+1.43 pp` over B2 (`+1.50 pp` in `mAP@50-95`) while reducing fused parameters by `41.8%` and T4 latency by `32.1%` compared with B2. Within the internal `A0-A6` configuration sweep, `A1` (`Color-Safe HardAug + mixup=0.1`) reaches the highest single-run test score (`89.76% mAP@50`, `59.08% mAP@50-95`), while `A6` reduces inter-color helmet confusion (`2-7%` vs. `1-12%`) and verifies zero-drift structural re-parameterization.

### 1.2. Edge Deployment Profiling (NVIDIA RTX 3050 Laptop GPU, 4 GB VRAM)

| Benchmark Dimension | Verified Outcome |
|---|---|
| Structural Re-Parameterization (`switch_to_deploy()`) | `9,788,575 -> 9,487,583` (`-300,992` params) -> `9,476,783` fused (`-10,800` BN fold); `0.00 pp` full-test mAP drift; `-5.1%` strict FP32 (`20.206 -> 19.177 ms`), `-13.8%` AMP FP16 (`11.321 -> 9.754 ms`) |
| Detector Optimization (`N=1 -> N=4`) | `12.16 ms` (`82.3 FPS`) -> `6.96 ms/frame` (`143.7 FPS`, `1.75x` GPU / `37.8x` CPU speedup) |
| Full-Test Precision Parity (`1,587` imgs) | Default `TF32 FP32`: `-0.004 pp` mAP@50, `0/30` spikes; unguarded `cuDNN 8.7.0` FP16 exposes `2/30` overflow spikes (`58.94% / 52.62%` mAP@50) resolved to `0/30` by automatic runtime guard |
| Class-Agnostic NMS (`conf=0.25, iou=0.45`) | Eliminates `169 -> 0` cross-class same-head duplicate pairs (`144` test images), reduces background FPs by `-17.49%` (`955 -> 788`), raises Micro-F1 `+0.87 pp` (`86.22% -> 87.09%`) with `0.00 pp` bare-head recall drop |
| Paired 1080p VMS + Non-Biometric Re-ID | `15.03 ms` (`66.5 FPS`) 3-Strip HSV/Lab+HOG; `15.22 ms` (`65.7 FPS`, `+0.19 ms` amortized) with Two-Stage MobileNetV3 Gate |
| Multi-Stream 1080p Scaling (25 FPS/stream SLA) | `N=1` (`45.8` TF32 / `45.3` AMP FPS) and `N=2` (`25.6` TF32 / `29.0` AMP FPS/stream) meet SLA; `N=4, 8` bounded by GPU/CPU decode |
| 10-Video & 3,000-Frame Soak Test | `10/10` site videos pass; `0.00 MB` CUDA VRAM drift across `3,000` frames; dead RTSP fails fast in `1.52 s` (HTTP 400) |
| Dual API Load Test (`C=10..100`, 1,400 reqs) | `446.7-501.1 RPS` single-process ASGI; `260.8-225.2 RPS` 6-container Docker stack (Nginx -> FastAPI Gateway -> PostgreSQL 16); `0.0%` HTTP errors |

---

## 2. Public Kaggle Reproducibility Catalog (16 GDUT-HWD Notebooks)

Archived copies of all 16 public `.ipynb` notebooks and their raw CSV/JSON artifacts are stored under `notebooks/gdut_official_kaggle/` and `notebooks/sandbox_backbone_comparison/` (full reproduction notes in [`KAGGLE_AND_REPRODUCIBILITY.md`](KAGGLE_AND_REPRODUCIBILITY.md)):

| # | Stage / Experiment | Public Kaggle Notebook URL |
|---:|---|---|
| 1 | Data Preparation & SHA-256 Pixel Deduplication (`3,174 -> 3,168`) | https://www.kaggle.com/code/nvthanh2004/gdut-dataset-preparation |
| 2 | Stage 1 Pretraining: Stock YOLOv8s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture1 |
| 3 | Stage 1 Pretraining: Stock YOLO11s | https://www.kaggle.com/code/nvthanh2004/gdut-structural-re-parameterize-yolo-architecture2 |
| 4 | Stage 2 Reference Evaluation: A0 (Stage 1 Reference) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a0 |
| 5 | Stage 2 Training: A1 (Color-Safe HardAug + Mixup) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a1 |
| 6 | Stage 2 Training: A2 (+ CoordConv Stem) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a2 |
| 7 | Stage 2 Training: A3 (+ Stride-2 RepConv: 7x YOLO11s / 7x YOLOv8s) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a3 |
| 8 | Stage 2 Training: A4 (+ Focal-EIoU Loss) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a4 |
| 9 | Stage 2 Training: A5 (+ BiFormerBlockLite at P5) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a5 |
| 10 | Stage 2 Training: A6 (Full Integration: CoordConv + 6x RepConv + BiFormer + Focal-EIoU) | https://www.kaggle.com/code/nvthanh2004/gdut-stage2-ablation-setup-full-train-run-a6 |
| 11 | Official Test Evaluation (All 14 Checkpoints, 1,587 Test Images) | https://www.kaggle.com/code/nvthanh2004/gdut-final-test-evaluation |
| 12 | Stage 1 Pretraining: Stock YOLO11n (Warm-Start for Baseline B1) | https://www.kaggle.com/code/nvthanh2004/gdut-stage1-yolo11n-for-dcrcf |
| 13 | Reproduced Baseline B2: YOLOv8s-DWR-ASPP-NWD | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolov8-dwr-aspp-nwd-stage1-finetune |
| 14 | Reproduced Baseline B1: YOLO11n-DCRCF | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-yolo11-dcrcf-stage1-finetune |
| 15 | Unified Protocol Comparator (B1 & B2 vs. Proposed A6) | https://www.kaggle.com/code/nvthanh2004/gdut-baseline-and-a6-stage1-protocol-comparison |
| 16 | Six-Generation Stage 1 Stock Backbone Screening (`YOLOv8s` through `YOLO26s`) | https://www.kaggle.com/code/tundng111/sandbox-gdut-v2-stage1-latest-backbones |

---

## 3. Repository Structure

```text
.
|-- custom_ablation_modules.py      # CoordConv, RepConv, BiFormerBlockLite, Focal-EIoU
|-- src/                            # AEGIS-CCTV Edge VMS (detector, ByteTrack, Re-ID, FSM, API, DB, UI)
|-- scripts/                        # Profiling, load-test, full-test audit, and weight export scripts
|-- tests/                          # Automated unit and integration test suite
|-- notebooks/
|   |-- gdut_official_kaggle/       # 15 GDUT-HWD Kaggle notebooks + raw CSV/JSON artifacts
|   `-- sandbox_backbone_comparison/# 6-generation GDUT-HWD Stage 1 backbone screening notebook
|-- Output/                         # Frozen RTX 3050 benchmark JSON/CSV logs
|-- deploy/nginx/                   # Reverse proxy configuration for 6-container deployment
|-- monitoring/                     # Prometheus scrape config and 15-panel Grafana dashboard
|-- paper/                          # IEEE LaTeX manuscript, BibTeX, figures, and compiled PDF
|-- video_test/                     # Sample 1080p construction site test video
|-- Dockerfile                      # GPU inference runtime container
|-- Dockerfile.gateway              # Slim no-PyTorch API gateway container
|-- docker-compose.enterprise.yml   # 6-container VMS stack (Nginx, Gateway, AI, Postgres, Prom, Grafana)
|-- docker-compose.edge-simulation.yml # Resource-capped 4 vCPU / 4 GB RAM single-node edge profile
`-- KAGGLE_AND_REPRODUCIBILITY.md   # All 16 public Kaggle notebook URLs & weight/dataset instructions
```

---

## 4. Quick Start

### 4.1. Local Environment & Weightless Test Suite

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run automated verification without requiring local GPU weights
CUDA_VISIBLE_DEVICES=-1 MODEL_PATH=ci_stub_missing.pt python -m pytest tests -q
```

### 4.2. Running AEGIS-CCTV Edge VMS Locally

1. Copy `.env.example` to `.env` and set `MODEL_PATH` to the fused deploy weight file `rep_yolo11s_gdut_a6_deploy.pt` (see `KAGGLE_AND_REPRODUCIBILITY.md` for how to export directly from the public Kaggle Stage 2 Run A6 checkpoint).
2. Start the dashboard:

```bash
python scripts/run_local_dashboard.py
```

Open `http://localhost:8000` in a modern browser. The bundled sample clip `video_test/construction_site_workers_1080p.mp4` loads automatically; live USB webcam inference is available via the binary WebSocket `/ws/webcam` tab.

### 4.3. Six-Container Enterprise Docker Stack

```bash
docker compose -f docker-compose.enterprise.yml config -q
docker compose -f docker-compose.enterprise.yml up -d --build
```

- VMS Dashboard (via Nginx): `http://localhost:8080`
- Prometheus Metrics: `http://localhost:9090`
- Grafana Dashboards: `http://localhost:3000`

---

## 5. Reproducibility & Artifacts

All 16 public GDUT-HWD Kaggle notebook links are listed in Section 2 above; see [`KAGGLE_AND_REPRODUCIBILITY.md`](KAGGLE_AND_REPRODUCIBILITY.md) for raw GDUT-HWD dataset preparation, weight export commands, and Docker verification steps.
