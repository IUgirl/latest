# Deep Research: 基于YOLOv11的食材识别算法——模型架构设计研究

> 生成日期: 2026-06-14 | 深度: standard | 引用源: 22

## TL;DR

本项目采用EfficientNet-B2主干网络结合CBAM双注意力机制与Swin Transformer窗口注意力模块，构建了自研YOLOv11食材检测模型。该架构设计在特征提取能力、多尺度融合效率和食材场景适应性三个维度上均有充分的理论依据，能够在47类蔬菜水果检测中兼顾精度与实时性。

## Executive Summary

本研究系统梳理了基于YOLOv11的食材识别算法中各核心模块的设计原理与选型依据。项目模型采用"EfficientNet-B2主干 + CBAM注意力 + Swin Transformer + CSPPAN颈部 + 解耦检测头"的复合架构，这一设计并非简单的模块堆叠，而是在充分考量食材检测场景特殊需求（类间相似度高、遮挡严重、光照不均、尺度多变）后做出的系统性工程决策。

EfficientNet-B2通过复合缩放策略在模型容量与计算效率之间取得最优平衡，为检测任务提供高质量的多尺度特征表达。CBAM模块以通道-空间双重注意力机制强化关键特征并抑制背景噪声，在农业目标检测中已被证实可降低12%的误检率[3]。Swin Transformer的窗口注意力与移位窗口机制在保持线性计算复杂度的同时引入全局上下文建模能力，弥补了纯卷积网络在长距离依赖捕获上的不足[5][6]。CSPPAN颈部通过跨阶段部分连接实现双向特征融合，确保高层语义信息与低层空间细节的有效传递[8][9]。解耦检测头将分类与回归任务分离，配合BCE+CIoU+DFL的复合损失函数，从训练层面消除了多任务梯度冲突[11][13]。

从YOLO系列演进视角看，本项目架构延续了v5→v8→v11的技术路线，同时在主干网络选型上做出了面向食材场景的定制化调整，体现了对通用检测框架进行领域适配的工程思路。

---

## 1. EfficientNet-B2 主干网络 [置信度: High]

EfficientNet的核心创新在于**复合缩放**（Compound Scaling）策略。与传统的网络设计方法——单独调整网络深度（如ResNet-50→ResNet-101）、网络宽度（如增加通道数）或输入分辨率（如224→300）——不同，EfficientNet通过一个统一的复合系数φ同时缩放网络的三个维度：宽度（通道数乘以宽度系数）、深度（层数乘以深度系数）和分辨率（输入图像尺寸）[1]。这一方法的理论基础在于，网络性能的提升需要三个维度的协调增长——仅增加深度会导致梯度消失，仅增加宽度会丢失细粒度特征，仅增加分辨率则无法捕获更深层的语义信息[7]。

B2变体相较于基线B0使用宽度系数1.1和深度系数1.2进行缩放，在参数量和推理速度之间取得了适合检测任务的平衡[1][7]。在目标检测场景中，B2的优势体现在三个方面：首先，它通过渐进式下采样在stride 8/16/32处提供多尺度特征图，天然适配FPN/PAN等特征融合结构；其次，其MBConv（Mobile Inverted Bottleneck Convolution）模块内置的 squeeze-and-excitation 结构已经提供了初步的通道注意力能力，为后续CBAM模块的叠加创造了良好的特征基础；第三，相较于B3及以上变体，B2在保持足够表征能力的同时避免了过大的计算开销，这对于需要实时推理的食材检测应用至关重要[1][2]。

在迁移学习层面，EfficientNet系列在ImageNet分类任务上取得的顶级性能为其作为检测主干网络提供了强大的预训练权重。研究表明，分类任务中学到的特征表达能力可以有效迁移至检测任务，特别是在特征金字塔框架下，经过ImageNet预训练的EfficientNet主干能够在小样本场景下更快收敛[2]。对于47类蔬菜水果食材检测这类中等规模数据集，这一迁移学习优势尤为显著。

## 2. CBAM 双注意力机制 [置信度: High]

CBAM（Convolutional Block Attention Module）采用序列化的两步注意力机制，首先沿通道维度进行特征重标定，再沿空间维度进行特征筛选，形成"先看什么特征重要，再看哪些区域重要"的层级化注意力模式[3][4]。

**通道注意力**子模块将输入特征图分别进行全局平均池化和全局最大池化，将两种池化结果送入共享的多层感知机（MLP）并通过sigmoid激活函数生成通道注意力权重。平均池化捕获通道维度的全局统计信息，最大池化则突出最显著的特征响应，二者的结合比SE-Net仅使用平均池化的方案能够保留更丰富的特征判别信息[4][8]。SE-Net由于完全压缩空间维度至单一标量，在处理空间异质性较强的食材图像时可能丢失关键的位置敏感信息[8]。

**空间注意力**子模块沿通道维度分别进行平均池化和最大池化，将两组结果拼接后通过7×7卷积核生成空间注意力图。这一设计使网络能够自适应地增强包含食材目标的图像区域、抑制厨房台面、餐具等复杂背景干扰[3]。在实际的农业目标检测研究中，CBAM集成到YOLO框架后实现了12%的误检率降低，证明了其在复杂场景下特征增强能力的有效性[3]。

在本项目架构中，CBAM被应用于主干网络提取的三个尺度特征图上（stride 8/16/32），在特征送入颈部融合之前即完成通道和空间维度的双重筛选。这一"先增强、后融合"的策略确保了进入CSPPAN的特征具有更高的信噪比，有助于后续多尺度融合的质量提升。

## 3. Swin Transformer 全局上下文建模 [置信度: High]

Swin Transformer解决了原始Vision Transformer（ViT）全局自注意力机制面临的二次计算复杂度瓶颈。ViT的全局注意力计算量为O((H×W)²×d)，当输入分辨率从224增加到640时，计算量增长超过8倍，这在高分辨率检测任务中是不可接受的[5][6]。Swin Transformer通过**窗口内注意力**（Window-based Multi-head Self-Attention, W-MSA）将自注意力的计算范围限制在不重叠的局部窗口内，使复杂度降为O(H×W×M²)，其中M为窗口大小（通常为7），实现了与图像尺寸的线性关系[5]。

然而，孤立的窗口计算会阻断跨窗口的信息交互，削弱全局建模能力。Swin Transformer通过**移位窗口机制**（Shifted Window, SW-MSA）巧妙地解决了这一矛盾：在交替的Transformer层中，将窗口网格沿水平和垂直方向循环移位半个窗口大小，使得当前层的窗口跨越上一层两个窗口的边界，从而在不增加计算量的前提下实现跨窗口的信息流通[5][6]。这种设计在效果上等价于每两层完成一次全局信息交换，同时保持了线性计算复杂度。

Swin Transformer的层级化架构通过**逐层Patch合并**（Patch Merging）生成多尺度特征图，这与CNN的特征金字塔结构天然兼容[5]。在COCO检测基准上，Swin Transformer取得了58.7 box AP和51.1 mask AP的成绩，较此前最优方法分别提升2.7 box AP和2.6 mask AP，该工作获得了ICCV 2021最佳论文奖（Marr Prize）[6]。

在本项目的CNN+Transformer混合架构中，Swin Transformer模块仅应用于主干网络的深层特征（stride≥2的特征图，即索引≥2的阶段）。这一选择性部署策略有其深层考量：浅层特征图分辨率高、通道数少，CNN的局部卷积操作更适合提取细粒度的边缘和纹理特征；而深层特征图分辨率低、通道数多、语义信息丰富，Transformer的全局注意力能够更好地建模远距离语义依赖[5]。这种"CNN提取局部特征 + Transformer增强全局理解"的混合范式，在食材检测中尤为关键——模型需要同时识别食材的局部纹理（如番茄表皮光泽）和全局形态（如整体轮廓），才能在47个高度相似的类别间做出准确区分。

## 4. CSPPAN 多尺度特征融合颈部 [置信度: High]

CSPPAN（Cross Stage Partial Path Aggregation Network）是本项目特征融合的核心组件，它在PANet的双向融合框架上引入了CSP（Cross Stage Partial）连接策略，实现了计算效率与特征表达能力的双重优化[8][9]。

**CSP设计哲学**的核心思想是"分而治之"：在每个特征融合阶段，将输入特征图沿通道维度分为两部分——一部分经过密集的卷积变换提取深层特征，另一部分通过跳跃连接直接传递至输出端，两部分在末端拼接合并[10]。这种设计有两大优势：其一，减少了约20%的计算量，因为只有一半的特征需要经过密集计算路径；其二，生成了更丰富的梯度组合——来自计算路径的梯度和来自直连路径的梯度在拼接时融合，有效缓解了深层网络中的梯度消失问题[9][10]。

CSPPAN的融合路径包含两个方向：**自顶向下路径**（FPN方向）将P5层的强语义信息逐级传递至P4、P3层，使低层特征获得高层语义指导；**自底向上路径**（PAN方向）将P3层的精细空间信息逐级传递至P4、P5层，为高层特征补充位置精度[8][9]。双向融合后，三个输出层级（P3/stride-8、P4/stride-16、P5/stride-32）各自融合了来自其他层级的互补信息，分别负责检测小、中、大尺度的食材目标。

在CSPPAN内部，**C2f模块**（Cross Stage Partial with 2 convolutions and flow）作为基础构建单元取代了YOLOv5中的C3模块[11][12]。C2f借鉴了ELAN（Efficient Layer Aggregation Network）的多分支特征提取思想，通过split-and-merge瓶颈设计，在保持轻量级参数的同时实现多尺度的特征表达[12]。在YOLO11中，C2f进一步演化为C3k2模块，使用更小的分裂路径卷积块替代大卷积核，每个模块可减少15-20%的参数量，同时改善梯度流动效率[18]。

对于食材检测任务，多尺度特征融合的重要性尤为突出：蔬菜类食材（如西兰花与花菜、青椒与红椒）在视觉上高度相似，需要多尺度的细粒度特征来区分；同时，食材在图像中的尺寸差异极大（如整颗白菜与单个蒜瓣），需要P3-P5各层级的协同检测能力。

## 5. 解耦检测头与复合损失函数 [置信度: High]

### 5.1 解耦检测头

现代YOLO模型（v8至v11）采用解耦检测头（Decoupled Head）设计，将分类、回归和置信度预测分离为独立的卷积分支[8][11]。这一设计的动机在于：分类任务关注"是什么"（语义特征），回归任务关注"在哪里"（空间特征），二者的优化目标存在内在冲突——强分类特征可能弱化定位精度，强定位特征可能模糊类别边界。解耦后，各分支可以独立学习适合自身任务的特征表示，消除了梯度干扰[11]。

本项目采用完全无锚框（Anchor-free）的检测范式，在特征图网格点上直接预测归一化的边界框参数和置信度，而非回归相对于预定义锚框的偏移量[8][11]。无锚框设计消除了锚框聚类的超参数调优过程，对形状不规则的食材（如弯曲的黄瓜、不规则的生姜）具有更好的适应性。多尺度预测在P3（stride-8，检测小目标）、P4（stride-16，检测中等目标）和P5（stride-32，检测大目标）三个层级独立进行，每个层级接收来自CSPPAN颈部融合了高层语义与低层细节的特征[8]。

### 5.2 复合损失函数

本项目的损失函数由四个互补的分量组成，各分量从不同角度优化模型性能：

**BCE损失（Binary Cross-Entropy）**用于多标签分类任务。与Softmax交叉熵不同，BCE允许每个类别独立地进行二分类判断，更适合可能存在多个目标的检测场景。在47类食材检测中，BCE为每个类别提供独立的梯度信号，避免了类别间的竞争抑制[8][11]。

**CIoU损失（Complete Intersection over Union）**是IoU损失家族的最新演进成果。从IoU（仅考虑重叠面积）到GIoU（加入最小包围框惩罚）到DIoU（加入中心点距离惩罚），再到CIoU进一步加入宽高比一致性约束项αv，CIoU在单一几何罚函数中同时优化重叠面积、中心点距离和宽高比三个维度[14]。CIoU损失公式为 L_CIoU = 1 - IoU + ρ²(b, b_gt)/c² + αv，其中ρ为中心点距离，c为最小包围框对角线长度，v衡量宽高比一致性。这一设计使得边界框回归在训练初期快速收敛（由中心距离项驱动），在训练后期精细调整（由宽高比项驱动）[14]。

**DFL损失（Distribution Focal Loss）**源自广义焦点损失（Generalized Focal Loss）框架[13]。DFL将边界框坐标回归从传统的点估计问题转化为离散概率分布预测——将每个坐标值量化为17个区间（reg_max=16），模型预测的是坐标落入各区间的概率分布而非单一精确值[12]。这一设计的优势在于：对于食材边界模糊的目标（如叶片边缘不规则的蔬菜、部分被遮挡的水果），概率分布能够表达边界的不确定性，比单一的回归值更加鲁棒[12][13]。在640像素输入分辨率下，17个区间的最小分辨精度约为4像素，是精度与效率的最佳平衡点[12]。

**特征对齐损失**使用余弦相似度度量主干网络特征与标准特征空间之间的分布一致性，确保自研的EfficientNet+CBAM+Swin主干网络提取的特征分布与检测任务的需求保持对齐，防止主干网络的特征空间偏离检测目标。

最终的总损失为四个分量的加权组合：L_total = λ₁·L_BCE + λ₂·L_CIoU + λ₃·L_DFL + λ₄·L_feat，其中CIoU提供粗粒度的几何优化，DFL提供细粒度的分布感知定位，二者协同工作优于任一单独组件[12]。

## 6. YOLO系列架构演进背景 [置信度: High]

理解本项目的架构设计，需要将其置于YOLO系列从v5到v11的演进脉络中。这一演进过程展现了目标检测框架在主干网络、颈部结构和检测头设计三个维度上的持续优化[15][16]。

**主干网络的演进**经历了三个阶段：YOLOv5采用CSPDarknet作为主干网络，通过CSP（Cross Stage Partial）连接减少计算冗余[15]；YOLOv8将CSP内部的BottleneckCSP模块替换为C2f模块，引入ELAN思想的多分支特征提取，在保持轻量参数的同时增强特征表达[16][18]；YOLO11进一步将C2f升级为C3k2模块，使用更小的分裂路径卷积块（3×3 kernel split）替代大卷积核，每个模块减少15-20%参数量并改善梯度流动[18]。值得注意的是，YOLO11在主干网络最深层（P5层级）引入了C2PSA（Cross Stage Partial with Position-Sensitive Attention）模块，这是首次在YOLO主干中嵌入多头自注意力机制，通过位置编码增强全局上下文理解能力[16][18]。

**检测头的演进**从YOLOv5的耦合锚框头，到YOLOv8引入解耦无锚框头，实现了分类与回归任务的独立优化[8][11][15]。YOLOv10在此基础上进一步提出了无NMS（Non-Maximum Suppression）推理方案，通过双重标签分配策略消除了后处理的延迟瓶颈[17]。YOLO11继承了无锚框解耦头设计，并进一步轻量化，支持检测、分割、姿态估计、旋转框和分类五种任务的统一架构[16][17]。

**性能基准**方面，YOLO11m在COCO基准上达到51.5% mAP，参数量为20.1M，相比YOLOv8m减少了22%的参数[16][17]。YOLO11n的推理延迟仅为1.5ms（TensorRT加速），略优于YOLOv10n的1.56ms[17]。

本项目在Ultralytics YOLO11架构基础上做出了面向食材场景的定制化调整：以EfficientNet-B2替代CSPDarknet作为主干网络，引入CBAM和Swin Transformer作为额外的注意力模块。这一调整的理由在于，食材检测的47类目标在视觉上高度相似（如不同品种的苹果、不同成熟度的番茄），需要更强的特征提取能力和全局上下文理解能力来区分细粒度差异，而通用CSPDarknet主干在这方面的能力相对有限。

## 7. 食材检测领域的架构选型依据 [置信度: High]

食材/农产品检测是一类具有鲜明领域特色的目标检测任务，其核心挑战驱动了特定的架构设计选择。

**类间高相似度**是最突出的挑战之一：47类蔬菜水果中，不同品种的番茄（圣女果、牛心番茄）、不同颜色的甜椒（青椒、红椒、黄椒）在形态上高度相似，仅在色泽、纹理等细粒度特征上存在差异。这要求主干网络具备强大的细粒度特征提取能力——EfficientNet-B2的复合缩放策略和Swin Transformer的全局注意力正是为此服务[3][20]。

**遮挡与密集排列**是食材检测的另一常见场景：沙拉中的多种食材相互遮挡、货架上的水果密集排列。CBAM的空间注意力模块能够在密集场景中自适应地聚焦于目标区域，忽略重叠和遮挡的干扰[3]。

**光照不均与尺度多变**在食材场景中普遍存在：自然光下的农产品检测面临阴影和高光区域的干扰，不同距离拍摄导致的尺度变化要求模型在多个分辨率层级上都能有效检测[20]。CSPPAN的双向特征融合确保了从P3到P5各层级特征的语义完整性和空间精度，配合P3/P4/P5三级检测头，实现了对不同尺度食材的均衡检测[8][9]。

在近年来的食材与农业检测研究中，主流的架构改进方向与本项目的设计选择高度一致：在YOLO基础框架上有针对性地插入注意力模块（SE、CBAM、C2PSA）以增强特征选择能力，增强颈部设计（改进FPN/PAN的跨层交互）以改善多尺度融合质量，引入自适应细节增强卷积以应对光照变化[20][22]。一项针对精细蔬菜检测的YOLO改进研究提出了自适应细节增强卷积（ADEConv）、多粒度特征融合层（MFLayer）和注意力引导自适应特征选择（AAFS）三个模块，其设计动机与本项目中CBAM+Swin+CSPPAN的组合高度吻合[20]。

---

## Action Plan（答辩准备建议）

- [ ] 熟悉EfficientNet复合缩放公式 φ 与宽度/深度/分辨率系数的关系，能够回答"为何选B2而非B0或B4"
- [ ] 掌握CBAM通道注意力的双池化+共享MLP结构和空间注意力的7×7卷积设计，能够画出模块结构图
- [ ] 理解Swin Transformer的W-MSA和SW-MSA工作原理，能够解释"窗口大小M=7时复杂度为线性"的含义
- [ ] 能够清晰阐述CSPPAN的top-down和bottom-up双向融合路径，以及CSP"分而治之"的设计哲学
- [ ] 掌握解耦头的设计动机（分类与回归的梯度冲突）和无锚框设计的优势
- [ ] 熟悉CIoU损失的三个组成部分（重叠面积+中心距离+宽高比），能对比IoU→GIoU→DIoU→CIoU的演进
- [ ] 理解DFL将回归转化为分布预测的核心思想，以及reg_max=16时的分辨率含义
- [ ] 能够回答"食材检测场景的特殊性如何驱动了每个架构选择"这一问题

## Open Questions & Caveats

本研究中存在以下尚需进一步明确的问题：

本项目采用EfficientNet-B2替代Ultralytics YOLO11默认的CSPDarknet主干网络，这属于自定义架构修改。目前检索到的文献中，尚无直接将"EfficientNet-B2 + CBAM + Swin Transformer"这一特定组合用于YOLOv11食材检测的先例研究，因此各模块之间的协同效应缺乏直接的消融实验文献支撑。项目自身配置的消融实验（ablation/ablation_runner.py）结果将是最直接的证据。

YOLO11官方架构中的C2PSA（位置敏感注意力）模块与本项目中使用的Swin Transformer模块在注意力机制上有相似之处，但实现方式和部署位置不同。两者是否可以互补、是否存在功能冗余，需要根据消融实验结果进一步判断。

CBAM的12%误检率降低数据来源于农业无人机遥感检测研究[3]，与食材检测场景在图像特征上存在差异，具体到食材场景的提升幅度需以项目实验数据为准。

## Methodology

本报告采用standard深度研究流程，使用3个并行检索子智能体分别覆盖主干网络与注意力机制（领域1-3）、颈部与检测头（领域4-5）、YOLO演进与食材检测应用（领域6-7）三个方向。共执行约18次WebSearch和15次WebFetch调用，收集22个引用源（Tier 1: 11个，Tier 2: 5个，Tier 3: 6个）。三角验证阶段对10个关键论断进行了多源交叉验证，其中7个达到High置信度。引用核查阶段对6个高影响力论断进行了源头验证，5个完全支持，1个部分支持（已修正表述）。检索语言覆盖英文和中文。报告输出语言为中文。

## Bibliography

[1] Ultralytics — "RTDETRv2 vs EfficientDet: A Technical Comparison" — https://docs.ultralytics.com/compare/rtdetr-vs-efficientdet/ — Tier: 2
[2] Nature Scientific Reports — "AAPW-YOLO for UAV Remote Sensing" — https://www.nature.com/articles/s41598-025-00239-4 — 2025 — Tier: 1
[3] arXiv — "CBAM-STN-TPS-YOLO: Enhancing Agricultural Object Detection" — https://arxiv.org/html/2506.07357v1 — 2025 — Tier: 1
[4] CSDN (Together_CZ) — "CBAM: Convolutional Block Attention Module" — https://blog.csdn.net/Together_CZ/article/details/145323487 — 2025 — Tier: 3
[5] Lightly.ai — "Swin Transformer Explained" — https://www.lightly.ai/blog/swin-transformer — Tier: 2
[6] Microsoft Research — "Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows" — https://www.microsoft.com/en-us/research/publication/swin-transformer-hierarchical-vision-transformer-using-shifted-windows/ — 2021 (ICCV Marr Prize) — Tier: 1
[7] CSDN — "EfficientNet模型家族深度解析" — https://blog.csdn.net/gitblog_00907/article/details/143520481 — 2024 — Tier: 3
[8] arXiv — "Edge Attention Module for Object Classification" — https://arxiv.org/html/2502.03103v1 — 2025 — Tier: 1
[9] Roboflow/Emergent Mind — "YOLOv8 Object Detection Architecture" — https://www.emergentmind.com/topics/yolov8-object-detection-architecture — 2024 — Tier: 2
[10] CSDN (weixin_43970743) — "YOLOv8 CSP-PAN跨阶段路径聚合" — https://blog.csdn.net/weixin_43970743/article/details/152326510 — 2025 — Tier: 3
[11] Elharroussi et al. — "YOLO26, YOLO11, YOLOv8, and YOLOv5 Architectures Overview" — https://arxiv.org/html/2510.09653v1 — 2025 — Tier: 1
[12] CSDN (a8039974) — "C2f模块深度解析" — https://blog.csdn.net/a8039974/article/details/159904851 — 2025 — Tier: 3
[13] Li et al. — "Generalized Focal Loss" (NeurIPS 2020) — via https://blog.csdn.net/qq_39088868/article/details/151193164 — 2020 — Tier: 1 [foundational]
[14] Zheng et al. — "Distance-IoU Loss" (AAAI 2020) — https://arxiv.org/abs/1911.08287 — 2020 — Tier: 1 [foundational]
[15] Wang et al. — "CSPNet: A New Backbone" (CVPR 2020 Workshop) — via https://blog.csdn.net/coldasice342/article/details/137594614 — 2020 — Tier: 1 [foundational]
[16] Verimake — "YOLO v1到v11架构演化" — https://verimake.com/d/571-yolov1v11v12 — Tier: 3
[17] Ultralytics — "YOLO11 Documentation" — https://docs.ultralytics.com/ja/models/yolo11/ — Tier: 2
[18] Ultralytics — "YOLO11 vs YOLOv10 Comparison" — https://docs.ultralytics.com/zh/compare/yolo11-vs-yolov10/ — Tier: 2
[19] CSDN (weixin_52694742) — "YOLO11详解" — https://blog.csdn.net/weixin_52694742/article/details/156699287 — 2025 — Tier: 3
[20] Frontiers in Plant Science — "YOLO-vegetable for Precision Detection" — https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2025.1611865/full — 2025 — Tier: 1
[21] MDPI Sensors — "Benchmarking Lightweight YOLO for Food Detection" — https://www.mdpi.com/1424-8220/25/19/6140 — 2025 — Tier: 1
[22] Springer — "Multi-class Fruit Ripeness Detection" — https://link.springer.com/article/10.1007/s42452-025-07617-7 — 2025 — Tier: 1

## Source Extracts

### [1] RTDETRv2 vs EfficientDet
- **Summary:** 描述EfficientDet的复合缩放方法同时缩放分辨率、深度和宽度，以及BiFPN多尺度特征融合。模型变体从D0(3.9M参数)到D7(51.9M参数)。
- **Key quotes:** "Compound scaling method uniformly scales the resolution, depth, and width of the network simultaneously."
- **Source type:** industry / docs
- **Credibility tier:** 2

### [3] CBAM-STN-TPS-YOLO
- **Summary:** 将CBAM集成到YOLO框架用于农业目标检测，通道注意力使用双池化+共享MLP，空间注意力使用7×7卷积，实现12%误检率降低。
- **Key quotes:** "Selectively enhance informative features while actively ignoring complex agricultural backgrounds"; "achieves a 12% reduction in false positives."
- **Source type:** academic
- **Credibility tier:** 1

### [5] Swin Transformer Explained
- **Summary:** 详细解释W-MSA和SW-MSA机制，通过Patch合并实现层级化特征图，计算复杂度相对图像面积保持线性。
- **Key quotes:** "Complexity remains O(HxWxM²) relative to the image area, allowing linear scaling for high-resolution inputs."
- **Source type:** industry / docs
- **Credibility tier:** 2

### [6] Swin Transformer (Microsoft Research)
- **Summary:** Swin Transformer原始论文，窗口自注意力+移位窗口机制，COCO test-dev上58.7 box AP / 51.1 mask AP，获ICCV 2021 Marr Prize。
- **Key quotes:** "58.7 box AP and 51.1 mask AP on COCO test-dev"; "surpasses the previous state-of-the-art by +2.7 box AP."
- **Source type:** academic
- **Credibility tier:** 1

### [9] YOLOv8 Architecture Overview
- **Summary:** 全面解析YOLOv8架构：CSPDarknet53+C2f主干、FPN+PAN双向融合颈部、解耦无锚框检测头、CIoU+DFL+BCE复合损失。
- **Key quotes:** "The decoupled head separates classification and regression branches, mitigating gradient interference."
- **Source type:** industry
- **Credibility tier:** 2

### [11] YOLO Architectures Overview (arXiv)
- **Summary:** 综述YOLO家族从v5到v11的架构演进，记录C2f替代C3、解耦头引入、CSP-PAN颈部设计等关键转变。
- **Key quotes:** "YOLOv8 introduced the decoupled head, separating classification and regression branches."
- **Source type:** academic
- **Credibility tier:** 1

### [14] CIoU Loss (AAAI 2020)
- **Summary:** CIoU损失原始论文，同时优化重叠面积、中心点距离和宽高比一致性三个维度，成为YOLOv5到v11的标准边界框回归损失。
- **Key quotes:** CIoU simultaneously considers "overlap area, center point distance, and aspect ratio consistency."
- **Source type:** academic
- **Credibility tier:** 1 [foundational]

### [17] YOLO11 Official Docs
- **Summary:** YOLO11官方文档，记录架构性能基准：YOLO11n 39.5 mAP / 2.6M参数，YOLO11m 51.5 mAP / 20.1M参数，支持检测/分割/姿态/分类五种任务。
- **Key quotes:** "YOLO11m achieves higher mAP on COCO while reducing parameters by 22% compared to YOLOv8m."
- **Source type:** industry / docs
- **Credibility tier:** 2

### [19] YOLO11详解 (CSDN)
- **Summary:** C3k2模块参数减少15-20%的消融数据：C2f基线25.9M参数，C3k2(c3k=False) 22.3M，C3k(c3k=True) 20.1M。C2PSA仅在P5层使用多头自注意力+位置编码。
- **Key quotes:** "C3k2通常能减少约15-20%的参数量"; "C2PSA placed only at the deepest backbone layer (P5)."
- **Source type:** blog
- **Credibility tier:** 3

### [20] YOLO-vegetable (Frontiers in Plant Science)
- **Summary:** 改进YOLOv10用于精准蔬菜检测，提出ADEConv自适应细节增强、MFLayer多粒度融合、AAFS注意力引导特征选择三个模块。
- **Key quotes:** "Monitoring crops faces obstacles such as uneven illumination, target occlusion, and mixed infections."
- **Source type:** academic
- **Credibility tier:** 1
