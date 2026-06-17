"""标准YOLOv11 CSPDarknet骨干网络

为消融实验提供论文中"Baseline YOLOv11"对应的标准backbone，
与EfficientNet-B2形成对比。
"""

import torch
import torch.nn as nn
from models.utils import Conv


class Bottleneck(nn.Module):
    """标准Bottleneck模块（同CSPPAN中的定义）"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):
    """CSP Bottleneck with 2 convolutions（同CSPPAN中的定义）"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            [Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)]
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast（同CSPPAN中的定义）"""

    def __init__(self, c1, c2, k=5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        y3 = self.m(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], 1))


class YOLOv11CSPBackbone(nn.Module):
    """标准YOLOv11 CSPDarknet骨干网络

    输出三个尺度的特征图（stride 8, 16, 32），与EfficientNet-B2
    的out_indices=(2,3,4)对齐，可直接接入CSPPAN + DetectHead。

    Architecture (input 640x640):
        Stem:     Conv(3→32, s=2)  → 32×320×320
        Stage1:   Conv(32→64, s=2) → 64×160×160
                  C2f(64→64, n=3)  → 64×160×160
        Stage2:   Conv(64→128, s=2)→ 128×80×80   [P3, stride=8]
                  C2f(128→128, n=6)→ 128×80×80
        Stage3:   Conv(128→256, s=2)→256×40×40   [P4, stride=16]
                  C2f(256→256, n=6)→256×40×40
        Stage4:   Conv(256→512, s=2)→512×20×20   [P5, stride=32]
                  C2f(512→512, n=3)→512×20×20
                  SPPF(512→512)   →512×20×20

    Output: [P3(128ch, 80×80), P4(256ch, 40×40), P5(512ch, 20×20)]
    """

    def __init__(self):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            Conv(3, 32, k=3, s=2),   # 640 → 320
            Conv(32, 64, k=3, s=2),  # 320 → 160
            C2f(64, 64, n=3, shortcut=True),
        )

        # Stage 2: P3 (stride=8, 80×80)
        self.stage2 = nn.Sequential(
            Conv(64, 128, k=3, s=2),     # 160 → 80
            C2f(128, 128, n=6, shortcut=True),
        )

        # Stage 3: P4 (stride=16, 40×40)
        self.stage3 = nn.Sequential(
            Conv(128, 256, k=3, s=2),    # 80 → 40
            C2f(256, 256, n=6, shortcut=True),
        )

        # Stage 4: P5 (stride=32, 20×20)
        self.stage4_conv = Conv(256, 512, k=3, s=2)  # 40 → 20
        self.stage4_c2f = C2f(512, 512, n=3, shortcut=True)
        self.sppf = SPPF(512, 512)

        self._out_channels = [128, 256, 512]

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x):
        # Stem + Stage1
        x = self.stem(x)          # 64×160×160

        # Stage2 → P3 (stride=8)
        p3 = self.stage2(x)       # 128×80×80

        # Stage3 → P4 (stride=16)
        p4 = self.stage3(p3)      # 256×40×40

        # Stage4 → P5 (stride=32)
        p5 = self.stage4_conv(p4) # 512×20×20
        p5 = self.stage4_c2f(p5)
        p5 = self.sppf(p5)

        return [p3, p4, p5]
