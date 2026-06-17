import torch
import torch.nn as nn


class Conv(nn.Module):

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        if isinstance(k, (tuple, list)):
            kh, kw = k
        else:
            kh = kw = k
        if p is None:
            p = (kh // 2, kw // 2)
        elif isinstance(p, int):
            p = (p, p)
        self.conv = nn.Conv2d(c1, c2, (kh, kw), s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


def make_anchors(features, strides, grid_cell_offset=0.5):
    anchor_points = []
    stride_tensor = []
    for feat, stride in zip(features, strides):
        _, _, h, w = feat.shape
        sx = torch.arange(end=w, device=feat.device, dtype=feat.dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=feat.device, dtype=feat.dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing='ij')
        anchor_points.append(torch.stack([sx, sy], dim=-1).reshape(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, device=feat.device, dtype=feat.dtype))
    anchor_points = torch.cat(anchor_points, dim=0)
    stride_tensor = torch.cat(stride_tensor, dim=0)
    return anchor_points, stride_tensor


def decode_dfl(reg_pred, reg_max):
    b, _, h, w = reg_pred.shape
    reg_pred = reg_pred.reshape(b, 4, reg_max, h, w)
    reg_pred = reg_pred.softmax(dim=2)
    proj = torch.arange(end=reg_max, device=reg_pred.device, dtype=reg_pred.dtype)
    decoded = (reg_pred * proj.view(1, 1, -1, 1, 1)).sum(dim=2)
    return decoded


def dist2bbox(distance, anchor_points, xywh=True):
    lt, rb = distance.chunk(2, dim=-1)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat([c_xy, wh], dim=-1)
    return torch.cat([x1y1, x2y2], dim=-1)
