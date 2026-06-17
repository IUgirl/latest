import torch
import torch.nn as nn
import math
from models.utils import Conv


class DetectHead(nn.Module):

    def __init__(self, in_channels_list, num_classes, reg_max=16):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max

        self.cls_heads = nn.ModuleList()
        self.reg_heads = nn.ModuleList()

        for in_ch in in_channels_list:
            cls_block = nn.Sequential(
                Conv(in_ch, in_ch, 3, 1),
                Conv(in_ch, in_ch, 3, 1),
                nn.Conv2d(in_ch, num_classes, 1),
            )
            reg_block = nn.Sequential(
                Conv(in_ch, in_ch, 3, 1),
                Conv(in_ch, in_ch, 3, 1),
                nn.Conv2d(in_ch, reg_max * 4, 1),
            )
            self.cls_heads.append(cls_block)
            self.reg_heads.append(reg_block)

        self._initialize_biases()

    def _initialize_biases(self):
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for cls_head in self.cls_heads:
            bias = cls_head[-1].bias
            if bias is not None:
                nn.init.constant_(bias, bias_value)

    def forward(self, features):
        cls_outputs = []
        reg_outputs = []

        for i, feat in enumerate(features):
            cls_out = self.cls_heads[i](feat)
            reg_out = self.reg_heads[i](feat)
            cls_outputs.append(cls_out)
            reg_outputs.append(reg_out)

        return cls_outputs, reg_outputs
