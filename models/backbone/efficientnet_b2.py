import torch
import torch.nn as nn
import timm


class EfficientNetB2Backbone(nn.Module):

    def __init__(self, pretrained=True, out_indices=(2, 3, 4)):
        super().__init__()
        self.model = timm.create_model(
            'efficientnet_b2',
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        self._out_channels = self.model.feature_info.channels()

    @property
    def out_channels(self):
        return self._out_channels

    def forward(self, x):
        return self.model(x)
