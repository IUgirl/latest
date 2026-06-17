# YOLOv11 食材智能检测系统

基于 EfficientNet-B2 + CBAM + Swin Transformer 的自研 YOLOv11 食材检测系统，支持 47 类蔬菜水果检测。包含完整的训练、评估、推理和前后端可视化。

## 模型架构

```
输入图片 (640×640)
  → EfficientNet-B2 Backbone (stride 8/16/32)
  → CBAM 注意力 (通道 + 空间)
  → Swin Transformer (窗口注意力 + shift mask)
  → Channel Adapter (1×1 Conv → 256ch)
  → CSPPAN Neck (top-down + bottom-up 特征融合)
  → DetectHead (cls + reg × P3/P4/P5)
  → NMS 后处理
```

损失函数：BCE(cls) + CIoU(box) + DFL(regression) + KL 特征对齐

## 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+（GPU 训练）

## 安装

```bash
pip install -r requirements.txt
cd frontend && npm install
```

## 快速开始

### 1. 数据集准备

```bash
# 从 Roboflow 下载
python scripts/download_dataset.py --preset vegetables --api-key YOUR_KEY（chwM8i37JQzILgQHb9JM）

# 或手动放置到 data/vegetables/train|val|test/images + labels
# 标签格式：YOLO (class cx cy w h)，归一化坐标
```

### 2. 数据集验证

```bash
python scripts/analyze_dataset.py --config configs/train_config.yaml
```

### 3. 训练

```bash
python scripts/train.py --config configs/train_config.yaml --name my_experiment
```

权重保存到 `weights/my_experiment/best_model.pth`，日志写入 `results/logs/my_experiment/`。

### 4. 评估

```bash
python scripts/evaluate.py \
  --config configs/train_config.yaml \
  --weights weights/my_experiment/best_model.pth
```

### 5. 启动服务

```bash
# 后端 (自动检测最新权重)
python scripts/run_server.py --port 8000

# 前端
cd frontend && npm run dev

# 或 Windows 一键启动
scripts/start_all.bat
```

### 6. 消融实验

```bash
python ablation/ablation_runner.py --config configs/train_config.yaml --epochs 30
```

### 7. ONNX 导出

```bash
python scripts/export_onnx.py --weights weights/my_experiment/best_model.pth
```

### 8. 实验对比

```bash
python scripts/compare_experiments.py --dir weights
```

## 目录结构

```
├── models/                 # 模型定义
│   ├── backbone/           # EfficientNet-B2
│   ├── modules/            # CBAM, Swin Transformer
│   ├── neck/               # CSPPAN
│   ├── head/               # DetectHead
│   ├── utils.py            # 共享工具 (Conv, anchors, decode)
│   └── yolov11_food.py     # 主模型
├── losses/                 # 损失函数
├── data/                   # 数据集与增强
├── configs/                # YAML 配置
├── scripts/                # 训练/评估/导出脚本
├── backend/                # FastAPI 后端
├── frontend/               # Vue 3 前端
├── ablation/               # 消融实验
├── weights/                # 模型权重（训练后生成）
└── results/                # 训练结果（训练后生成）
```

## 配置说明

`configs/train_config.yaml` 主要参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `data.batch_size` | 16 | 受限于 GPU 显存 |
| `data.num_workers` | 16 | 数据加载线程数 |
| `model.img_size` | 640 | 输入分辨率 |
| `model.num_classes` | 47 | 类别数 |
| `model.use_cbam` | true | CBAM 注意力 |
| `model.use_swin` | true | Swin Transformer |
| `optimizer.lr` | 0.0005 | 学习率 |
| `scheduler.warmup_epochs` | 3 | 预热轮数 |
| `training.epochs` | 100 | 训练轮数 |
| `training.patience` | 15 | 早停耐心值 |

## API 端点

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 + 模型信息 |
| `/classes` | GET | 类别列表 |
| `/detect/image` | POST | 图片检测（JSON） |
| `/detect/image/visual` | POST | 图片检测（标注图） |
| `/detect/video` | POST | 视频检测（SSE） |
| `/ws/camera` | WS | 实时摄像头检测 |

## 训练监控

```bash
tensorboard --logdir results/logs
```

TensorBoard 记录：
- `loss/train`, `loss/val` — 各分量 loss (cls/box/dfl/feat)
- `loss_step/` — 每 50 batch 的 step 级 loss
- `metrics/mAP50` — 每 5 epoch 的 mAP@0.5
- `lr` — 学习率变化

## 硬件建议

| 配置 | batch_size | num_workers |
|------|-----------|-------------|
| RTX 3060 (12GB) | 4-8 | 4 |
| RTX 4090 (24GB) | 8-16 | 8 |
| RTX 6000 Ada (48GB) | 16 | 16 |
| A100 (80GB) | 32-64 | 16 |
