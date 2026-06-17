import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone.efficientnet_b2 import EfficientNetB2Backbone
from .backbone.yolov11_csp import YOLOv11CSPBackbone
from .modules.cbam import CBAM
from .modules.swin_transformer import SwinTransformerModule
from .neck.csp_pan import CSPPAN
from .head.detect_head import DetectHead
from .utils import make_anchors, decode_dfl, dist2bbox


class ChannelAdapter(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


def _nms(boxes, scores, iou_threshold=0.45):
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])
        inter = torch.clamp(xx2 - xx1, min=0) * torch.clamp(yy2 - yy1, min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
        inds = torch.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


class YOLOv11FoodDetection(nn.Module):

    def __init__(
        self,
        num_classes=20,
        backbone_type='efficientnet_b2',
        backbone_pretrained=True,
        use_cbam=True,
        use_swin=True,
        cbam_reduction=16,
        swin_heads=4,
        swin_depth=2,
        reg_max=16,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_type = backbone_type
        self.use_cbam = use_cbam
        self.use_swin = use_swin
        self.reg_max = reg_max
        self.strides = [8, 16, 32]

        # 根据backbone_type创建对应的骨干网络
        if backbone_type == 'yolov11_csp':
            self.backbone = YOLOv11CSPBackbone()
        elif backbone_type == 'efficientnet_b2':
            self.backbone = EfficientNetB2Backbone(pretrained=backbone_pretrained)
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}. "
                             f"Supported: 'efficientnet_b2', 'yolov11_csp'")
        backbone_channels = self.backbone.out_channels

        neck_out_channels = 256
        self.select_indices = [0, 1, 2]
        selected_channels = [backbone_channels[i] for i in self.select_indices]

        self.adapters = nn.ModuleList([
            ChannelAdapter(ch, neck_out_channels) for ch in selected_channels
        ])

        if use_cbam:
            self.cbam_modules = nn.ModuleList([
                CBAM(ch, reduction=cbam_reduction) for ch in selected_channels
            ])

        if use_swin:
            swin_layers = []
            self.swin_active_indices = []
            for i, ch in enumerate(selected_channels):
                # Apply Swin to deeper feature levels (last 2 of 3)
                if i >= 1:
                    swin_layers.append(SwinTransformerModule(
                        in_channels=ch,
                        num_heads=swin_heads,
                        window_size=min(7, max(4, int(ch ** 0.5))),
                        depth=swin_depth,
                    ))
                    self.swin_active_indices.append(i)
                else:
                    swin_layers.append(nn.Identity())
            self.swin_modules = nn.ModuleList(swin_layers)

        self.neck = CSPPAN(in_channels_list=[neck_out_channels] * 3, out_channels=neck_out_channels)
        self.head = DetectHead(
            in_channels_list=[neck_out_channels] * 3,
            num_classes=num_classes,
            reg_max=reg_max,
        )

    def forward(self, x):
        backbone_features = self.backbone(x)

        neck_input = []
        for i, sel_idx in enumerate(self.select_indices):
            feat = backbone_features[sel_idx]

            if self.use_cbam:
                feat = self.cbam_modules[i](feat)

            if self.use_swin and not isinstance(self.swin_modules[i], nn.Identity):
                feat = self.swin_modules[i](feat)

            feat = self.adapters[i](feat)
            neck_input.append(feat)

        neck_features = self.neck(neck_input)
        cls_outputs, reg_outputs = self.head(neck_features)

        return cls_outputs, reg_outputs

    def detect(self, x, conf_threshold=0.25, iou_threshold=0.45):
        self.eval()
        with torch.no_grad():
            cls_outputs, reg_outputs = self.forward(x)
            return self._postprocess(cls_outputs, reg_outputs, conf_threshold, iou_threshold)

    def _postprocess(self, cls_outputs, reg_outputs, conf_threshold, iou_threshold):
        anchor_points, stride_tensor = make_anchors(cls_outputs, self.strides)

        all_cls = []
        all_reg = []
        for cls_out, reg_out in zip(cls_outputs, reg_outputs):
            b, c, h, w = cls_out.shape
            all_cls.append(cls_out.reshape(b, self.num_classes, -1))
            decoded = decode_dfl(reg_out, self.reg_max)
            all_reg.append(decoded.reshape(b, 4, -1))

        cls_cat = torch.cat(all_cls, dim=2).permute(0, 2, 1)
        reg_cat = torch.cat(all_reg, dim=2).permute(0, 2, 1)

        bbox_pred = dist2bbox(reg_cat, anchor_points.unsqueeze(0), xywh=True)
        bbox_pred = bbox_pred * stride_tensor.unsqueeze(0)

        all_detections = []
        for b in range(cls_cat.shape[0]):
            scores = cls_cat[b].sigmoid()
            max_scores, class_ids = scores.max(dim=1)
            mask = max_scores > conf_threshold
            if mask.any():
                filtered_scores = max_scores[mask]
                filtered_boxes = bbox_pred[b][mask]
                filtered_classes = class_ids[mask]

                unique_classes = filtered_classes.unique()
                keep_indices = []
                for c in unique_classes:
                    cls_mask = filtered_classes == c
                    cls_scores = filtered_scores[cls_mask]
                    cls_boxes = filtered_boxes[cls_mask]
                    nms_keep = _nms(cls_boxes, cls_scores, iou_threshold)
                    orig_indices = torch.where(cls_mask)[0][nms_keep]
                    keep_indices.append(orig_indices)
                keep_indices = torch.cat(keep_indices)

                if keep_indices.numel() == 0:
                    det = {
                        'scores': torch.tensor([], device=filtered_scores.device),
                        'class_ids': torch.tensor([], device=filtered_scores.device, dtype=torch.long),
                        'boxes': torch.tensor([], device=filtered_scores.device).reshape(0, 4),
                    }
                else:
                    det = {
                    'scores': filtered_scores[keep_indices],
                    'class_ids': filtered_classes[keep_indices],
                    'boxes': filtered_boxes[keep_indices],
                }
            else:
                det = {
                    'scores': torch.tensor([], device=cls_cat.device),
                    'class_ids': torch.tensor([], device=cls_cat.device, dtype=torch.long),
                    'boxes': torch.tensor([], device=cls_cat.device).reshape(0, 4),
                }
            all_detections.append(det)

        return all_detections
