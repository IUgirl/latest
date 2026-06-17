## YOLOv11 食材检测项目 — 架构审查报告

审查日期: 2026-06-15 | 审查范围: 全部源码 (26个Python文件, 3个YAML配置)

---

### 严重问题 (Critical) — 会导致运行时崩溃或结果错误

**C1. 数据增强中 bounding box 与 class label 失同步 (数据损坏)**

`data/augmentation.py` 的增强管线中，`_random_resized_crop` (第108行) 和 `_random_shift_scale_rotate` (第192行) 在过滤不合规的 bbox 时，只裁剪了 `boxes` 数组而没有同步裁剪 `labels` 数组。后续的 `_filter_boxes` (第48行) 假设 boxes 和 labels 长度一致，用 boxes 的索引去过滤 labels，导致：标签错位（把A类的标注标成B类）或索引越界崩溃。

受影响的代码路径：
- `_random_resized_crop` 第108行: `keep = (crop_areas > 100) & (visibility > 0.3); boxes = b[keep]` — labels 未同步
- `_random_shift_scale_rotate` 第192行: `keep = (...); boxes = boxes[keep]` — labels 未同步
- `__call__` 第47行: `labels = labels[valid]` — valid 基于已裁剪的 boxes 计算，与原始 labels 长度不匹配

修复建议：在 `_random_resized_crop` 和 `_random_shift_scale_rotate` 中同时返回 `keep` 索引或直接同步裁剪 labels。

---

**C2. 验证集仅有 1 张图片 (训练无效)**

`data/fruits_veg/val/` 目录下只有 1 张图片 + 1 个标注文件。这意味着 val_loader 仅有 1 个 batch (batch_size=16 下为 1 张图)，所有验证损失和 mAP 指标基于单张图计算，完全不具备统计意义。训练循环中的 early stopping、best model 选择、学习率调度全部依赖这个不可靠的验证指标。

修复建议：从训练集中分出 10-20% 作为验证集，或补充更多验证数据。

---

**C3. 测试集目录不存在 (评估崩溃)**

`train_config.yaml` 指定 `test_path: data/fruits_veg/test`，但该目录在项目中不存在。运行 `scripts/evaluate.py` 时 `FoodDataset` 构造函数会抛出 `FileNotFoundError`。

修复建议：创建 test 目录或从 train_config.yaml 中移除 test_path，让 evaluate.py 支持使用 val 作为测试集。

---

**C4. ONNX 导出 weights_only=True 导致加载失败**

`scripts/export_onnx.py` 第40行使用 `weights_only=True` 加载 checkpoint：
```python
checkpoint = torch.load(str(weights_path), map_location=device, weights_only=True)
```
但 checkpoint 中包含 `config`（嵌套dict）、`optimizer_state_dict` 等非张量对象，PyTorch 2.6+ 的 `weights_only=True` 安全策略会拒绝反序列化这些对象，导致 RuntimeError。`evaluate.py` 和 `ablation_runner.py` 已正确使用 `weights_only=False`。

修复建议：改为 `weights_only=False`。

---

**C5. ONNX 导出输出为 list，dynamic_axes 无法匹配**

`yolov11_food.py` 的 `forward()` 返回 `(cls_outputs, reg_outputs)` 其中每个元素是 **list of tensors**（3个尺度各一个张量）。但 `export_onnx.py` 的 `dynamic_axes` 只指定了 `'cls_outputs'` 和 `'reg_outputs'` 两个名字，ONNX 无法将 list 中的每个张量映射到这些名字。导出大概率失败或产出不正确的模型。

修复建议：在 forward 中把 list 拼接为单个张量后再输出，或者在 export 时用 tuple 输出并逐个命名。

---

**C6. 三处类别数不一致 (29 vs 47 vs 20)**

| 位置 | 类别数 | 来源 |
|---|---|---|
| `food_dataset.py` FOOD_CLASSES | 20 | 硬编码（中餐类别） |
| `train_config.yaml` classes | 29 | fruits_veg 数据集 |
| `dataset_vegetables.yaml` names | 47 | vegetables 数据集 |
| `data/fruits_veg/data.yaml` names | 29 | fruits_veg 数据集 |

`FOOD_CLASSES` 是硬编码的20个中餐类别（rice, noodles, bread 等），与实际使用的任何一个数据集都不匹配。虽然当 dataset_yaml 存在时会优先使用 yaml 中的类别名，但作为 fallback 的 20 类会导致 num_classes 不匹配错误。

---

**C7. 消融实验结果来自不同数据集**

`results/ablation/ablation_results.json` 中的结果基于 47 类 vegetables 数据集生成（包含 avocado, beet, bell pepper 等），而当前 `train_config.yaml` 配置的是 29 类 fruits_veg 数据集（apple, banana, beetroot 等）。如果重新运行消融实验，会用 29 类数据集训练，结果将与已有结果完全不可比。

---

### 中等问题 (Medium) — 可能在特定条件下出问题

**M1. Swin Transformer window_size 基于通道数而非空间尺寸**

`yolov11_food.py` 第107行:
```python
window_size=min(7, max(4, int(ch ** 0.5)))
```
用通道数的平方根来计算 window_size。对于 CSP backbone 的 P5 层 (512 通道)，window_size = max(4, 22) → 被 clamp 到 7。但 P4 层 (256 通道) window_size = max(4, 16) → 也被 clamp 到 7。这个公式没有实际意义，应该基于空间分辨率 (H, W) 来确定 window_size。

修复建议：改为固定的 `window_size=7`（Swin 论文默认值），或在 SwinTransformerModule 中接受空间尺寸参数。

---

**M2. AdamW 的 betas 参数使用不当**

`scripts/train.py` 第131行:
```python
optimizer = AdamW(params, lr=opt_cfg['lr'],
                  betas=(opt_cfg.get('momentum', 0.937), 0.999))
```
SGD 的 momentum (0.937) 被直接作为 AdamW 的 beta1。虽然数值上可行（Adam 论文推荐 0.9），但这个命名和传参方式有误导性，且 0.937 并非 AdamW 的标准推荐值。

---

**M3. detect() 方法隐式修改模型模式**

`yolov11_food.py` 第143行:
```python
def detect(self, x, conf_threshold=0.25, iou_threshold=0.45):
    self.eval()
```
每次调用 `detect()` 都会把模型设为 eval 模式。如果在训练循环中意外调用了 `detect()`（比如 compute_map 中），会导致 BatchNorm 和 Dropout 行为切换。虽然当前代码中 compute_map 在 model.eval() 之后调用，但这个隐式行为是不安全的。

---

**M4. _calc_feat_align_loss 设计不合理**

`food_loss.py` 第380行的 "特征对齐损失" 计算相邻 FPN 层的平均类别概率 KL 散度。不同 FPN 层级检测不同尺度的目标，强制它们的类别分布相似没有理论依据，可能反而会干扰模型学习。这个损失的实际效果存疑。

---

**M5. dataset_vegetables.yaml 路径指向不存在的目录**

`configs/dataset_vegetables.yaml` 中的路径指向 `D:\trae_projects\yolov11\data\vegetables`，这是一个不存在的路径（可能在旧开发环境中有效）。

---

**M6. torch.cuda.empty_cache() 未检查 CUDA 可用性**

`ablation_runner.py` 第474行直接调用 `torch.cuda.empty_cache()`。在 CPU-only 环境下虽然不会崩溃（PyTorch 内部处理），但这是一个不好的实践。

---

**M7. 消融实验中 "标准Loss" vs "自定义Loss" 的区别不仅仅是损失函数**

`ablation_runner.py` 第155-172行：`use_custom_loss=False` 时不仅把 `feat_align_weight` 设为 0，还把所有损失权重改为默认值（cls=1.0, box=2.0, dfl=0.5），而 Full Model 使用的是配置文件中指定的权重（如 feat_align_weight=0.05）。这使得消融实验的对比不完全公平。

---

**M8. 图片上传无大小限制 (安全风险)**

`backend/app.py` 的图片上传端点（`/detect/image`、`/detect/video`）没有限制文件大小。恶意用户可以上传超大文件导致内存耗尽。视频端点还把整个视频读入内存后写入临时文件。

修复建议：限制上传大小，如 `file.read(max_size=10*1024*1024)`。

---

### 轻微问题 (Minor) — 代码质量和设计问题

**m1. Bottleneck/C2f/SPPF 重复定义**

相同的模块在 `models/neck/csp_pan.py` 和 `models/backbone/yolov11_csp.py` 中各定义了一次。应提取到 `models/utils.py` 或公共模块中统一引用。

**m2. Python 纯循环 NMS 性能差**

`yolov11_food.py` 的 `_nms` 使用纯 Python while 循环，对于大量检测框性能极差。应使用 `torchvision.ops.nms` 或 `torchvision.ops.batched_nms`。

**m3. @app.on_event("startup") 已弃用**

FastAPI 推荐使用 lifespan context manager 替代 `on_event`。当前代码在 FastAPI 新版本中会产生 deprecation warning。

**m4. CORS allow_origins=["*"] 安全风险**

`backend/app.py` 第31行允许所有来源的跨域请求，生产环境应限制为具体的前端域名。

**m5. TensorBoard add_scalars vs add_scalar**

`train.py` 使用 `add_scalars` 把多个损失写在一个图表里，不如分别使用 `add_scalar` 更灵活。

**m6. 消融实验评估在 val_loader 上进行**

`ablation_runner.py` 的 `train_ablation` 用 val_loader 做最终评估（第238行）。由于验证集仅 1 张图（C2），评估结果无意义。即使验证集修复，在训练数据上调参后又在验证集上评估也会导致指标偏高。

**m7. num_workers=16 在 Windows 上可能出问题**

`train_config.yaml` 配置 `num_workers: 16`。Windows 下 DataLoader 使用 spawn 创建子进程，16 个 worker 可能导致启动缓慢或端口冲突。建议 Windows 上设为 0-4。

---

### 问题统计

| 严重程度 | 数量 | 编号 |
|---|---|---|
| Critical | 7 | C1-C7 |
| Medium | 8 | M1-M8 |
| Minor | 7 | m1-m7 |
| **合计** | **22** | |

---

### 优先修复建议

1. **最优先修复 C1** (增强管线 label 失同步)：这是静默数据损坏 bug，训练一直在用部分错误的标签学习，直接影响模型精度。
2. **其次修复 C2+C3** (验证集/测试集)：没有可靠的验证集，所有指标和 early stopping 都不可信。
3. **然后修复 C4+C5** (ONNX 导出)：如果项目需要部署，这两个 bug 会完全阻断导出流程。
4. **最后统一 C6+C7** (类别数/数据集)：确保配置、代码、数据三者一致后再重新跑消融实验。
