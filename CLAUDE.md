# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Custom YOLOv11 food detection system (not Ultralytics). Detects food ingredients using EfficientNet-B2 backbone with CBAM and Swin Transformer attention, CSPPAN neck, and a custom detection head. Full-stack: Python/PyTorch backend + Vue 3 frontend.

## Commands

### Training
```bash
python scripts/train.py --config configs/train_config.yaml
```
Checkpoints saved to `weights/`, logs to `results/logs`. Supports early stopping (patience=15) and divergence rollback (auto-restores last good checkpoint on loss divergence).

### Evaluation
```bash
python scripts/evaluate.py --config configs/train_config.yaml --weights weights/best_model.pth
```

### Dataset Download
```bash
python scripts/download_dataset.py --preset vegetables --api-key YOUR_KEY
```
Presets: `vegetables` (47 classes), `fruits_veg` (29 classes). Both from Roboflow.

### Backend (FastAPI)
```bash
python scripts/run_server.py --port 8000
```
Endpoints: `GET /health`, `GET /classes`, `POST /detect/image`, `POST /detect/image/visual`, `POST /detect/video`, `WS /ws/camera`

### Frontend (Vue 3 + Vite)
```bash
cd frontend && npm run dev
```
Dev server on port 3000, proxies `/api` to `http://localhost:8000` and `/ws` to `ws://localhost:8000`.

### Start Both (Windows)
```bash
scripts/start_all.bat
```

### Ablation Study
```bash
python ablation/ablation_runner.py --config configs/train_config.yaml --epochs 30
```
Runs 5 configs matching thesis Table 3-4: baseline YOLOv11 (CSP backbone), +EfficientNet-B2, +CBAM, +Swin, Full (+FoodDetectionLoss).

### Dependencies
```bash
pip install -r requirements.txt
```

## Architecture

### Model Pipeline (`models/`)

```
Input Image (640x640)
  → EfficientNet-B2 Backbone (timm, features_only, indices [1,2,3,4])
  → CBAM attention (all 3 selected features)
  → Swin Transformer (deeper features only, index >= 2)
  → Channel Adapters (1x1 Conv→BN→SiLU → 256 channels)
  → CSPPAN Neck (top-down + bottom-up fusion with C2f blocks)
  → DetectHead (cls + reg branches per P3/P4/P5 scale)
  → NMS postprocessing
```

### Key Classes
- `YOLOv11FoodDetection` — main model (`models/yolov11_food.py`), orchestrates full pipeline
- `FoodDetectionLoss` — composite loss: BCE (cls) + CIoU (box) + DFL (regression) + feature alignment cosine similarity (`losses/food_loss.py`)
- `FoodDataset` — PyTorch Dataset reading YOLO-format labels (class cx cy w h) (`data/food_dataset.py`)
- `FoodDetector` — inference wrapper for backend (`backend/services/detector.py`)

### Backend (`backend/`)
FastAPI app with `FoodDetector` service. REST endpoints for image/video, WebSocket for real-time camera.

### Frontend (`frontend/`)
Vue 3 + Element Plus SPA. 4 views: Dashboard, ImageDetection, VideoDetection, CameraDetection.

### Import Convention
Scripts use `sys.path.insert` to add the project root — no package installation. The project root must be on `sys.path` for imports to work.

## Configuration

Training config is YAML-based (`configs/train_config.yaml`): AdamW optimizer, cosine annealing with warmup, image size 640, batch 16. Key paths: `weights/` for checkpoints, `results/logs` for TensorBoard logs.

## Notes

- No test suite exists.
- No `.gitignore`, linting, CI/CD, or Docker configuration.
- `weights/` and `data/` are empty by default — download dataset and train before running backend.
- UI text is in Chinese (食材智能检测系统 = Food Ingredient Intelligent Detection System).
