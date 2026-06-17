# YOLOv11 食材检测项目缺陷分析报告

生成日期: 2026-06-15 | 分析范围: 全项目 31 个 Python 文件（约 6900 行）

---

## 一、严重缺陷（5 个）—— 影响模型正确性或训练有效性

### 1. 特征对齐损失数学错误

**文件**: `losses/food_loss.py`，第 380-399 行 `_calc_feat_align_loss`

**问题**: 对每个类别独立做 sigmoid，然后在多类别维度上计算 KL 散度 `(p * log(p/q)).sum()`。sigmoid 后各类别概率互不相关，总和不为 1，不构成有效的概率分布，KL 散度在数学上不成立。

```python
# 问题代码示意
p = cls_score.sigmoid()       # shape: [N, 47]，每列独立，和≠1
q = other_cls_score.sigmoid()  # shape: [N, 47]，同理
kl = (p * (p.log() - q.log())).sum(-1).mean()  # KL散度假设p和q是概率分布
```

**影响**: `feat_align_weight=0.05`（配置文件中的值），虽然权重不大，但损失项的梯度可能无意义，干扰训练。

**修复建议**: 对各类别做 softmax（`softmax(cls_score, dim=-1)`）使其归一化为有效分布，或改用 L2 距离 / cosine 相似度 / JS 散度作为替代。

---

### 2. 数据增强中标签与边界框不对齐

**文件**: `data/augmentation.py`

- `_random_resized_crop`（第 73-122 行）: 过滤掉面积太小或可见度太低的框时，只更新了 `boxes` 数组，没有同步过滤 `class_labels`。后续 `_random_shift_scale_rotate` 同理。
- 最终的 `_filter_boxes`（第 48 行）基于当前 `boxes` 数组做索引过滤，但 labels 早已因之前的不完全过滤而偏移。

**影响**: 训练时框的类别标签可能错位，导致模型学习到错误的类别-框对应关系。

**修复建议**: 所有过滤操作同时维护 boxes 和 labels 的对齐。可以将 boxes 和 labels 打包为结构化数组一起过滤，或使用统一索引。

---

### 3. FOOD_CLASSES 与实际类别数不匹配

**文件**: `data/food_dataset.py`，第 15-35 行

**问题**: `FOOD_CLASSES` 硬编码了 20 种食材（rice, noodles, bread...），但配置文件 `configs/train_config.yaml` 定义了 47 类（almond, apple...watermelon）。

`from_yaml` 函数（第 151-193 行）可以解析 YAML 中的类别名，但 `FOOD_CLASSES` 作为模块级默认值会在多处引用（如 `backend/services/detector.py` 第 55-56 行 fallback 时）。

**影响**: 如果代码路径走到 `FOOD_CLASSES` 作为 fallback（比如 checkpoint 中没有 class_names），推理时会使用错误的 20 类别名。

**修复建议**: 将 `FOOD_CLASSES` 更新为 47 类，或改为从配置文件动态加载，避免硬编码。

---

### 4. 灰度图/RGBA 图像导致崩溃

**文件**: `data/food_dataset.py`，`__getitem__` 方法

**问题**: 代码直接执行 `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`，假设所有图像都是 3 通道 BGR。如果遇到灰度图（1 通道）或 RGBA 图像（4 通道），`cvtColor` 会抛出错误。

同问题也存在于 `backend/services/detector.py` 的 `_preprocess`（第 87-99 行），但那里已有灰度图和 RGBA 的处理。

**影响**: 数据集中混入非标准格式图片时，训练直接崩溃。

**修复建议**: 在 `__getitem__` 中添加通道检测：灰度图用 `cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)`，RGBA 用 `cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)`。

---

### 5. 学习率恢复机制可能无效

**文件**: `scripts/train.py`，第 477-479 行（发散回退逻辑）

```python
for i, base_lr in enumerate(scheduler.base_lrs):
    scheduler.base_lrs[i] = base_lr * 0.5
```

**问题**: `SequentialLR.base_lrs` 是一个 property，访问它时代理到当前活跃的 scheduler。直接写入 `scheduler.base_lrs[i]` 可能不会正确更新底层 `CosineAnnealingLR` 的内部状态（`CosineAnnealingLR` 使用构造函数传入的 `T_max` 和 `eta_min` 来计算当前 LR，不依赖 `base_lrs` 列表）。

**影响**: 训练发散时，LR 回退机制实际上没有生效，模型可能无法从发散中恢复。

**修复建议**: 改用 `scheduler.get_last_lr()` 获取当前 LR，然后创建新的 scheduler 实例。或者直接在 `CosineAnnealingLR` 上操作。

---

## 二、中等缺陷（7 个）—— 影响健壮性或使用体验

### 6. Checkpoint 加载安全性不一致

**文件**: 
- `scripts/evaluate.py` 第 260 行: `weights_only=False` — 允许 pickle 反序列化，存在安全隐患
- `backend/services/detector.py` 第 64 行: `weights_only=True` — 正确做法
- `ablation/ablation_runner.py` 第 221 行: `weights_only=False` — 同样不安全

**影响**: 攻击者可通过恶意 checkpoint 执行任意代码。同一项目内安全策略不一致是维护隐患。

**修复建议**: 统一使用 `weights_only=True`，如需加载 config 等非 tensor 数据，单独处理。

---

### 7. 消融实验训练缺少 NaN/Inf 检查

**文件**: `ablation/ablation_runner.py`，`train_ablation` 函数（第 169-218 行）

**问题**: 主训练脚本 `scripts/train.py` 有完善的 NaN/Inf 检测和跳过逻辑，但消融实验的训练循环完全缺失这些保护。

**影响**: 消融实验中某轮出现 NaN 损失不会跳过也不会警告，直接污染后续梯度。

**修复建议**: 将主训练脚本中的 NaN/Inf 检测逻辑提取为公共函数，在消融实验中也使用。

---

### 8. 模型加载阻塞事件循环

**文件**: `backend/app.py`，第 79-85 行

```python
@app.on_event("startup")
async def startup_event():
    get_detector()  # 同步调用，阻塞整个事件循环
```

**问题**: `get_detector()` 内部同步调用 `torch.load()` 和模型初始化，在 async 函数中执行会阻塞 FastAPI 事件循环。

**影响**: 服务启动期间无法响应任何请求（包括健康检查）。模型较大时启动耗时可能数秒甚至数十秒。

**修复建议**: 使用 `run_in_executor` 将模型加载放到线程池中执行。

---

### 9. 无 GPU 资源清理

**文件**: `backend/app.py`

**问题**: FastAPI 应用没有注册 shutdown 事件来清理 GPU 显存（`torch.cuda.empty_cache()`、`del model`）。

**影响**: 进程重启或异常退出时 GPU 显存可能泄漏，多次重启后导致 OOM。

**修复建议**: 添加 `@app.on_event("shutdown")` 处理函数。

---

### 10. 模型加载失败后服务仍启动

**文件**: `backend/app.py`，第 79-85 行

```python
except Exception as e:
    print(f"Warning: Model failed to load: {e}")
```

**问题**: 模型加载失败时只打印警告，detector 保持为 None，服务正常启动。后续所有检测请求都会遇到 `AttributeError`（detector is None）。

**影响**: 服务表面上正常运行（/health 返回"healthy"），但实际无法提供检测功能。

**修复建议**: 模型加载失败时应让服务启动失败，或在每个接口中返回明确的"模型未就绪"错误。

---

### 11. fallback resize 时边界框未缩放

**文件**: `data/food_dataset.py`，`__getitem__` 方法

**问题**: 当 albumentations transform 失败（如某些增强组合不兼容），代码回退到简单的 `cv2.resize(image, (640, 640))`，但没有同时缩放 boxes 坐标从原始尺寸到 640x640。

**影响**: 回退路径的样本边界框坐标错误，属于标注噪声。

**修复建议**: 在回退路径中同步缩放 boxes：`boxes[:, [0,2]] *= 640/orig_w`、`boxes[:, [1,3]] *= 640/orig_h`。

---

### 12. 模型文件缺失时使用随机权重

**文件**: `backend/services/detector.py`，第 52-62 行

```python
if not os.path.exists(weights_path):
    print(f"Warning: Weights file not found at {weights_path}. Using random weights.")
    # 创建随机权重模型
    self.model = YOLOv11FoodDetection(...)
```

**问题**: 权重文件不存在时不报错，而是用随机初始化的模型，所有预测都是垃圾。

**影响**: 用户可能不知道模型实际上没有加载有效权重，看到检测结果时误以为是模型能力问题。

**修复建议**: 权重文件缺失时应抛出明确异常，阻止服务启动或返回错误信息。

---

## 三、轻微缺陷及改进建议（7+ 个）

### 13. `base_lrs` 直接写入问题

**文件**: `scripts/train.py`，第 478 行

除前文所述的发散回退（severity 严重）外，`scheduler.base_lrs[i] = base_lr * 0.5` 的写法本身也不健壮——`base_lrs` 是 property，PyTorch 不保证其 setter 行为。

---

### 14. 消融实验 num_workers=0

**文件**: `ablation/ablation_runner.py`，第 115 行

硬编码 `num_workers=0`，而配置文件设了 `num_workers: 16`。消融实验的数据加载会比预期慢很多。

修复: 改为 `num_workers=config['data'].get('num_workers', 4)`。

---

### 15. CORS 配置过于宽松

**文件**: `backend/app.py`，第 30 行

`allow_origins=["*"]` 允许任意来源访问。对生产环境是安全隐患。

---

### 16. 无输入验证和速率限制

**文件**: `backend/app.py`

上传接口未限制文件大小，未对请求频率做限制。大文件或高频请求可导致内存耗尽或 GPU 过载。

---

### 17. 缺少测试

项目中未发现任何单元测试或集成测试文件（无 `tests/` 目录，无 `test_*.py` 文件）。

---

### 18. 缺少 CI/CD 和代码质量工具

无 `setup.cfg`、`pyproject.toml` 中的 lint 配置，无 GitHub Actions 或其他 CI 流程。

---

### 19. 消融实验 `_evaluate_loss` 返回占位值

**文件**: `ablation/ablation_runner.py`，第 253 行

`return total_loss / max(n, 1), 0, 0` — 后两个值（val_cls, val_box）始终为 0，未计算真实的分类/回归损失分解。

---

### 20. `evaluate.py` 不支持 dataset_yaml

**文件**: `scripts/evaluate.py`，`run_evaluation` 函数

评估时直接拼接 `test_path/images` 和 `test_path/labels`，不检查 dataset_yaml 中的路径配置，与训练脚本的行为不一致。

---

## 四、汇总统计

| 严重程度 | 数量 | 主要影响 |
|---------|------|---------|
| 严重 (Critical) | 5 | 数学错误、数据错位、崩溃 |
| 中等 (Moderate) | 7 | 安全性、健壮性、可用性 |
| 轻微 (Minor) | 7+ | 性能、可维护性、工程规范 |

**建议优先修复**: 严重缺陷 #1（特征对齐损失）、#2（标签/框不对齐）、#4（灰度图崩溃）这三项直接影响模型训练质量，应在答辩前修复并有消融实验数据支撑说明。
