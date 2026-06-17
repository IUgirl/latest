# 论文与项目代码数据差异分析报告

> 生成日期: 2026-06-15
> 论文: 《基于YOLOv11的食材识别算法设计与实现》 (22105122-赵文杰)
> 项目路径: D:\Claud Code\yolov11

---

## 总体评估

经逐项比对，论文中描述的算法实现、训练配置、数据集和实验结果与项目代码的实际状态存在 **14项差异**，其中 **5项为严重差异**（涉及损失函数类型、数据集规模、学习率等核心要素），**9项为中度差异**（涉及超参数数值、增强策略等）。以下按严重程度排序逐一说明。

---

## 一、严重差异 (Critical)

### 差异1: 损失函数类型完全不符

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| 分类损失 | VFL (Varifocal Loss)，IoU-aware 分类损失 | **BCE (Binary Cross-Entropy)**，标准二分类交叉熵 |
| 回归损失 | WIoU (Wise-IoU)，带动态非单调聚焦 | **CIoU (Complete IoU)**，含中心距离和长宽比惩罚 |
| 分布损失 | DFL (Distribution Focal Loss) | DFL (一致) |
| 特征对齐 | 未提及 | Feature Alignment Loss (KL散度，跨FPN层) |

论文声称使用「WIoU + Varifocal Loss + DFL」三组件损失，而实际代码 `losses/food_loss.py` 实现的是「BCE + CIoU + DFL + Feature Alignment Loss」四组件损失。WIoU 和 CIoU 是不同的 IoU 变体，VFL 和 BCE 是不同的分类损失范式，这是本质性的矛盾。论文还给出了具体的损失权重：WIoU=7.5、VFL=0.5、DFL=1.5，与代码中的 cls=1.0、box=2.0、dfl=0.5、feat_align=0.05 完全不一致。

**代码证据** (`losses/food_loss.py`):
- 第202行: `self.bce_cls = nn.BCEWithLogitsLoss(reduction='none')` — 使用 BCE，非 VFL
- 第322行: `iou = _bbox_iou(pred_boxes_fg, target_boxes_fg, iou_type='ciou')` — 使用 CIoU，非 WIoU
- 第283行: `loss_feat_align = self._calc_feat_align_loss(cls_preds)` — 有特征对齐损失，论文未提

---

### 差异2: 数据集规模 — 约390倍差距

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| 数据集名称 | Combined Vegetables & Fruits (Roboflow Food-Ingredients-Dataset) | data/fruits_veg |
| 类别数 | 47 | **29** (实际数据) |
| 图像数量 | ~42,000 张 | **~108 张** (107 train + 1 val) |
| 数据划分 | 有 train/val/test 完整划分 | train=107, val=1, test=空 |

论文声称使用来自 Roboflow 的 Food-Ingredients-Dataset，包含 47 个类别约 42,000 张图像。但项目实际数据集 `data/fruits_veg/` 仅有 29 个类别约 108 张图像，训练集和验证集几乎不可用 (val仅1张)。用108张图像训练出论文报告的 85.5% mAP@0.5 在技术上几乎不可能。

**代码证据**:
- `data/fruits_veg/data.yaml`: `nc: 29`，且类别名与 config 的47类不匹配
- `configs/train_config.yaml`: 指向 `data/vegetables/` (目录不存在)，列出47类，与实际数据文件夹 `fruits_veg` 不一致

---

### 差异3: 学习率 — 20倍差距

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| 初始学习率 | 0.01 | **0.0005** |

论文第3.6.2节训练参数表中注明学习率为 0.01，而 `configs/train_config.yaml` 第73行: `lr: 0.0005`，相差20倍。0.01 的学习率对于 AdamW + 已经预训练的 EfficientNet-B2 而言通常过高，极易导致发散。论文同时宣称学习率 0.01 且训练150 epoch并最终收敛，与深度学习实践常识存在矛盾。

**代码证据** (`configs/train_config.yaml` 第73行):
```yaml
optimizer:
  lr: 0.0005
```

---

### 差异4: 消融实验Baseline定义矛盾

论文表3-4的消融实验结构:
```
Baseline YOLOv11         → mAP@0.5 = 61.3%
+ EfficientNet-B2        → mAP@0.5 = 44.1%  (下降17.2%!)
+ EfficientNet-B2 + CBAM → mAP@0.5 = 71.8%
+ + CBAM + Swin          → mAP@0.5 = 81.4%
+ + + FoodDetectionLoss  → mAP@0.5 = 85.5%
```

代码中消融实验结构 (`ablation/ablation_runner.py` 第26-57行):
```
yolov11_baseline:  YOLOv11 CSP backbone (no CBAM, no Swin, standard loss)
effnet_b2:         + EfficientNet-B2 (no CBAM, no Swin, standard loss)
effnet_cbam:       + EfficientNet-B2 + CBAM (standard loss)
effnet_cbam_swin:  + EfficientNet-B2 + CBAM + Swin Transformer (standard loss)
full:              Full Model (+ FoodDetectionLoss custom loss)
```

> **已修复 (2026-06-15)**: 代码消融实验结构已调整为与论文表3-4完全对齐。原代码使用 `baseline`/`cbam`/`swin`/`full_no_loss`/`full` 5个配置，缺少论文中的"原始YOLOv11 CSP backbone"基线，且多了一个"Swin-only (无CBAM)"配置。现已修正。

**修复后状态**: 消融实验代码现已与论文表3-4的结构对齐，但论文报告的具体 mAP/Precision/Recall/FPS 数值需重新运行实验获取。

---

### 差异5: 数据增强策略完全不同

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| Mosaic 增强 | 有 | **无** |
| MixUp (0.1) | 有 | **无** |
| 随机缩放 | 480~800 | 无 (固定640 resize crop) |
| HSV 变换 | 有 | 无 (用的是 ColorJitter) |
| 随机裁剪+翻转 | 未明确提及 | 有 (RandomResizedCrop, flip) |
| ShiftScaleRotate | 未提及 | 有 |
| 高斯噪声/模糊 | 未提及 | 有 |

论文第3.6.3节明确描述了 Mosaic 增强和 MixUp (比例0.1)，以及 480~800 的随机缩放策略和 HSV 颜色空间变换。但实际代码 `data/augmentation.py` 使用的是 RandomResizedCrop + 翻转 + ShiftScaleRotate + ColorJitter + 高斯噪声/模糊，完全不包含 Mosaic 和 MixUp。这是两种完全不同的数据增强管线。

---

## 二、中度差异 (Moderate)

### 差异6: 训练Epoch数

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| 总Epoch | 150 | **100** |

论文第3.6.2节训练参数表注明 `Epoch 150`，config 第84行: `epochs: 100`。

---

### 差异7: Batch Size

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| Batch Size | 32 | **16** |

论文训练参数表注明 `32`，config 第51行: `batch_size: 16`。虽然论文标注了 "GPU 32"，但实际配置值确实是16。

---

### 差异8: Weight Decay

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| Weight Decay | 0.0001 | **0.0005** |

论文训练参数表中 weight decay 为 0.0001，config 第76行: `weight_decay: 0.0005`。

---

### 差异9: 损失函数权重

论文训练参数表:
- WIoU 权重: 7.5
- VFL 权重: 0.5
- DFL 权重: 1.5

代码 config:
- cls_weight: 1.0 (论文说 VFL=0.5)
- box_weight: 2.0 (论文说 WIoU=7.5)
- dfl_weight: 0.5 (论文说 DFL=1.5)
- feat_align_weight: 0.05 (论文未提及)

---

### 差异10: 运行环境

| 维度 | 论文描述 | 代码实际 |
|------|----------|----------|
| 操作系统 | Ubuntu 24.04 LTS | Windows 10 |
| PyTorch | 2.0.1 | 当前环境 |
| CUDA | 13.0 | 当前环境 |
| Python | 3.13.12 | 3.14 |

论文第3.6.1节注明的实验环境与项目实际运行的 Windows 环境不一致。CUDA 13.0 这个版本号也不标准（NVIDIA CUDA 版本号通常为 11.x, 12.x）。

---

### 差异11: Neck 模块描述

论文架构图中 Neck 部分标记为 C3K2 模块 (n=2)，SPPF 与 C2PSA 替换为 Swin Transformer。实际代码 `models/neck/csp_pan.py` 使用 C2f 类模块实现 CSP-PAN 结构，Swin Transformer 是独立模块插入 neck 中，并非"替换 C2PSA"。

---

### 差异12: 数据集路径冲突

- `configs/train_config.yaml` 中配置的数据路径为 `data/vegetables/`（此目录不存在）
- 实际数据目录为 `data/fruits_veg/`，仅29类、108张图
- 论文声称的数据集为 Roboflow "Food-Ingredients-Dataset"，47类、42,000张图

三重不一致：config → 实际文件夹 → 论文描述，三者各指向不同的数据集。

---

### 差异13: 类别列表不匹配

| 来源 | 类别数 | 示例差异 |
|------|--------|----------|
| 论文声称 | 47 | (论文未列出完整类别表) |
| config.yaml | 47 | 含 almond, asparagus, blackberry, blueberry, brussels sprouts, celery, garlic, green bean, green onion, hot pepper, lime, mandarin, mushroom, pattypan squash, raspberry, strawberry, vegetable marrow 等 |
| 实际 data.yaml | 29 | 含 beetroot, capsicum, chilli pepper, ginger, mango, pomegranate, soy beans, spinach, sweet potato, sweetpotato 等 |
| food_dataset.py 硬编码 | 20 | rice, noodles, bread, chicken, pork, beef, fish, egg, tofu 等(完全不同) |

config 的47类和实际数据的29类有部分重叠但不完全一致。而 `data/food_dataset.py` 中硬编码的 `FOOD_CLASSES` 又是完全不同的20个食物类别（米饭、面条等），与果蔬数据集完全无关。

---

### 差异14: 论文报告的实验结果无法从项目重现

论文表3-4给出了完整的消融实验数据（含5组实验的 mAP@0.5、mAP@0.5:0.95、Precision、Recall、FPS），最终结果 mAP@0.5 = 85.5%，FPS = 125。但：

1. 项目实际数据仅108张图，在此规模下无法训练出有意义的检测模型
2. `results/ablation/` 目录很可能为空（消融实验从未实际运行）
3. 论文中声称的 Baseline YOLOv11 (61.3%) 在代码中不存在
4. 损失函数类型和训练超参数与代码不一致，即使运行也无法复现论文数值

---

## 三、需要答辩时注意的问题

以下问题若在答辩中被问及，需要有合理解释：

1. **"你的损失函数到底是什么？论文说 WIoU+VFL，代码是 BCE+CIoU，哪个是对的？"**

2. **"你的数据集只有108张图，怎么训练出85.5%的mAP的？42,000张图的数据集在哪里？"**

3. **"学习率0.01是怎么定下来的？AdamW用这个学习率训练EfficientNet-B2预训练模型不会发散吗？"**

4. **"消融实验中 Baseline YOLOv11 换成 EfficientNet-B2 后 mAP 反而从61.3%降到44.1%，这合理吗？你怎么解释？"**

5. **"论文说用了Mosaic和MixUp增强，但代码里没有实现，这些消融实验的效果从哪来的？"**

---

## 四、建议的修正方向

针对答辩准备：

1. **损失函数**: 确定实际使用的是 BCE+CIoU+DFL+FeatureAlign 还是 WIoU+VFL+DFL，统一论文和代码
2. **数据集**: 要么补齐42,000张图的数据集并在服务器上实际训练，要么在论文中如实描述实际使用的数据规模
3. **超参数**: 将论文训练参数表中的数值与 config.yaml 对齐，或反之
4. **消融实验**: 基于统一后的代码和数据集重新运行消融实验，用实际结果替换论文中的数值
5. **增强策略**: 在代码中实现 Mosaic 和 MixUp，或从论文中删除相关描述
