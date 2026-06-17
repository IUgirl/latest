import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils import Conv


class Bottleneck(nn.Module):

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f(nn.Module):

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


class Upsample(nn.Module):

    def __init__(self, scale_factor=2, mode='nearest'):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode=self.mode)


class CSPPAN(nn.Module):

    def __init__(self, in_channels_list, out_channels=256):
        super().__init__()
        self.reduce_layers = nn.ModuleList([
            Conv(in_ch, out_channels, 1, 1) for in_ch in in_channels_list
        ])

        self.top_down_blocks = nn.ModuleList([
            C2f(out_channels * 2, out_channels, n=2, shortcut=False),
            C2f(out_channels * 2, out_channels, n=2, shortcut=False),
        ])

        self.bottom_up_blocks = nn.ModuleList([
            C2f(out_channels * 2, out_channels, n=2, shortcut=False),
            C2f(out_channels * 2, out_channels, n=2, shortcut=False),
        ])

        self.downsample_convs = nn.ModuleList([
            Conv(out_channels, out_channels, 3, 2),
            Conv(out_channels, out_channels, 3, 2),
        ])

        self.upsample = Upsample(scale_factor=2, mode='nearest')

    def forward(self, features):
        c3, c4, c5 = features
        p3 = self.reduce_layers[0](c3)
        p4 = self.reduce_layers[1](c4)
        p5 = self.reduce_layers[2](c5)

        p5_up = self.upsample(p5)
        p4 = self.top_down_blocks[0](torch.cat([p4, p5_up], 1))
        p4_up = self.upsample(p4)
        p3 = self.top_down_blocks[1](torch.cat([p3, p4_up], 1))

        p3_down = self.downsample_convs[0](p3)
        p4 = self.bottom_up_blocks[0](torch.cat([p3_down, p4], 1))
        p4_down = self.downsample_convs[1](p4)
        p5 = self.bottom_up_blocks[1](torch.cat([p4_down, p5], 1))

        return [p3, p4, p5]
