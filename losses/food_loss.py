import torch
import torch.nn as nn
import torch.nn.functional as F
from models.utils import make_anchors, decode_dfl, dist2bbox


def _bbox_iou(pred_boxes, target_boxes, iou_type='ciou', eps=1e-7):
    pred_boxes = pred_boxes.clamp(min=0)
    target_boxes = target_boxes.clamp(min=0)

    px1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
    py1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
    px2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
    py2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2

    tx1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
    ty1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
    tx2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
    ty2 = target_boxes[:, 1] + target_boxes[:, 3] / 2

    inter_x1 = torch.max(px1, tx1)
    inter_y1 = torch.max(py1, ty1)
    inter_x2 = torch.min(px2, tx2)
    inter_y2 = torch.min(py2, ty2)

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    pred_area = pred_boxes[:, 2] * pred_boxes[:, 3]
    target_area = target_boxes[:, 2] * target_boxes[:, 3]
    union_area = pred_area + target_area - inter_area + eps
    iou = inter_area / union_area

    enclose_x1 = torch.min(px1, tx1)
    enclose_y1 = torch.min(py1, ty1)
    enclose_x2 = torch.max(px2, tx2)
    enclose_y2 = torch.max(py2, ty2)

    center_dist = (pred_boxes[:, 0] - target_boxes[:, 0]) ** 2 + (pred_boxes[:, 1] - target_boxes[:, 1]) ** 2
    enclose_diag = (enclose_x2 - enclose_x1) ** 2 + (enclose_y2 - enclose_y1) ** 2 + eps

    if iou_type == 'iou':
        return iou
    elif iou_type == 'giou':
        enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)
        giou = iou - (enclose_area - union_area) / (enclose_area + eps)
        return giou
    elif iou_type == 'diou':
        return iou - center_dist / enclose_diag
    elif iou_type == 'ciou':
        atan_pred = torch.atan2(pred_boxes[:, 2], pred_boxes[:, 3] + eps)
        atan_target = torch.atan2(target_boxes[:, 2], target_boxes[:, 3] + eps)
        v = (4 / (torch.pi ** 2)) * (atan_pred - atan_target) ** 2
        alpha = v / (1 - iou + v + eps)
        return iou - center_dist / enclose_diag - alpha * v
    return iou


class TaskAlignedAssigner(nn.Module):

    def __init__(self, topk=13, num_classes=20, alpha=1.0, beta=6.0):
        super().__init__()
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta

    @torch.no_grad()
    def forward(self, cls_scores, decoded_bboxes, anchor_points, stride_tensor, gt_labels, gt_bboxes, mask_gt):
        bs, n_anchors, _ = cls_scores.shape

        if n_anchors == 0 or gt_bboxes.shape[1] == 0:
            return (
                torch.full_like(cls_scores, -1.0),
                torch.zeros_like(cls_scores),
                torch.zeros(bs, n_anchors, 4, device=cls_scores.device),
                torch.zeros(bs, n_anchors, dtype=torch.bool, device=cls_scores.device),
            )

        cls_cost = cls_scores.sigmoid().pow(self.alpha)

        pair_wise_iou = self._batch_iou(decoded_bboxes, gt_bboxes)

        pair_wise_iou_cost = 1 - pair_wise_iou.pow(self.beta)

        num_gt = gt_bboxes.shape[1]
        gt_labels_expanded = gt_labels.view(bs, 1, num_gt).expand_as(
            torch.zeros(bs, n_anchors, num_gt, device=cls_scores.device)
        )

        valid_mask = mask_gt.unsqueeze(1).expand(-1, n_anchors, -1)

        matching_matrix = torch.zeros(bs, n_anchors, num_gt, device=cls_scores.device)

        for b in range(bs):
            if not mask_gt[b].any():
                continue

            cost = torch.zeros(n_anchors, num_gt, device=cls_scores.device)
            for g in range(num_gt):
                if not mask_gt[b, g]:
                    continue
                cls_idx = gt_labels[b, g].long()
                cls_idx = min(cls_idx, self.num_classes - 1)
                cost[:, g] = cls_cost[b, :, cls_idx] * (1 - pair_wise_iou_cost[b, :, g])

            topk_val = min(n_anchors, mask_gt[b].sum().int().item() * self.topk)
            if topk_val < 1:
                topk_val = 1
            topk_indices = cost.topk(topk_val, dim=0).indices
            for g in range(num_gt):
                if not mask_gt[b, g]:
                    continue
                matching_matrix[b, topk_indices[:, g], g] = 1.0

        anchor_matching_gt = matching_matrix.sum(dim=2)
        multi_match_mask = anchor_matching_gt > 1
        if multi_match_mask.any():
            for b in range(bs):
                multi_idx = torch.where(multi_match_mask[b])[0]
                for idx in multi_idx:
                    best_gt = matching_matrix[b, idx].argmax()
                    matching_matrix[b, idx] = 0
                    matching_matrix[b, idx, best_gt] = 1.0

        fg_mask = matching_matrix.sum(dim=2) > 0
        matched_gt_idx = matching_matrix.argmax(dim=2)

        target_labels = torch.full((bs, n_anchors), -1.0, device=cls_scores.device)
        target_bboxes = torch.zeros(bs, n_anchors, 4, device=cls_scores.device)
        target_scores = torch.zeros(bs, n_anchors, self.num_classes, device=cls_scores.device)

        for b in range(bs):
            if not fg_mask[b].any():
                continue
            matched_indices = torch.where(fg_mask[b])[0]
            gt_indices = matched_gt_idx[b, matched_indices]

            target_labels[b, matched_indices] = gt_labels[b, gt_indices].float()
            target_bboxes[b, matched_indices] = gt_bboxes[b, gt_indices]

            for k, (mi, gi) in enumerate(zip(matched_indices, gt_indices)):
                cls_idx = gt_labels[b, gi].long()
                cls_idx = min(cls_idx, self.num_classes - 1)
                target_scores[b, mi, cls_idx] = 1.0

        return target_labels, target_scores, target_bboxes, fg_mask

    @staticmethod
    def _batch_iou(boxes1, boxes2):
        bs, n, _ = boxes1.shape
        _, g, _ = boxes2.shape

        b1_xy = boxes1[:, :, :2]
        b1_wh = boxes1[:, :, 2:4]
        b2_xy = boxes2[:, :, :2]
        b2_wh = boxes2[:, :, 2:4]

        b1_x1y1 = b1_xy - b1_wh / 2
        b1_x2y2 = b1_xy + b1_wh / 2
        b2_x1y1 = b2_xy - b2_wh / 2
        b2_x2y2 = b2_xy + b2_wh / 2

        inter_x1y1 = torch.max(b1_x1y1.unsqueeze(2), b2_x1y1.unsqueeze(1))
        inter_x2y2 = torch.min(b1_x2y2.unsqueeze(2), b2_x2y2.unsqueeze(1))
        inter_wh = torch.clamp(inter_x2y2 - inter_x1y1, min=0)
        inter_area = inter_wh[..., 0] * inter_wh[..., 1]

        b1_area = b1_wh[:, :, 0] * b1_wh[:, :, 1]
        b2_area = b2_wh[:, :, 0] * b2_wh[:, :, 1]
        union_area = b1_area.unsqueeze(2) + b2_area.unsqueeze(1) - inter_area + 1e-7

        return inter_area / union_area


class FoodDetectionLoss(nn.Module):

    def __init__(
        self,
        num_classes,
        reg_max=16,
        strides=(8, 16, 32),
        cls_weight=1.0,
        box_weight=2.0,
        dfl_weight=0.5,
        feat_align_weight=0.2,
        assigner_topk=13,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.strides = strides
        self.cls_weight = cls_weight
        self.box_weight = box_weight
        self.dfl_weight = dfl_weight
        self.feat_align_weight = feat_align_weight

        self.assigner = TaskAlignedAssigner(
            topk=assigner_topk,
            num_classes=num_classes,
            alpha=1.0,
            beta=6.0,
        )
        self.bce_cls = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, cls_preds, reg_preds, targets):
        device = cls_preds[0].device
        batch_size = cls_preds[0].shape[0]

        anchor_points, stride_tensor = make_anchors(cls_preds, self.strides)

        all_cls = []
        all_reg = []
        all_raw_reg = []
        for cls_out, reg_out in zip(cls_preds, reg_preds):
            b, c, h, w = cls_out.shape
            all_cls.append(cls_out.reshape(b, self.num_classes, -1).permute(0, 2, 1))
            decoded = decode_dfl(reg_out, self.reg_max)
            all_reg.append(decoded.reshape(b, 4, -1).permute(0, 2, 1))
            all_raw_reg.append(reg_out.reshape(b, self.reg_max * 4, -1).permute(0, 2, 1))

        pred_scores = torch.cat(all_cls, dim=1)
        pred_dist = torch.cat(all_reg, dim=1)
        pred_raw_dist = torch.cat(all_raw_reg, dim=1)

        pred_bboxes = dist2bbox(pred_dist, anchor_points.unsqueeze(0).expand(batch_size, -1, -1), xywh=True)
        pred_bboxes_for_loss = pred_bboxes * stride_tensor.unsqueeze(0)
        pred_bboxes_abs = pred_bboxes_for_loss

        target_labels_list = []
        target_scores_list = []
        target_bboxes_list = []
        fg_mask_list = []

        for b in range(batch_size):
            gt = targets[targets[:, 0] == b]
            if gt.shape[0] == 0:
                n_anchors = pred_scores.shape[1]
                target_labels_list.append(torch.full((n_anchors,), -1, device=device, dtype=torch.long))
                target_scores_list.append(torch.zeros(n_anchors, self.num_classes, device=device))
                target_bboxes_list.append(torch.zeros(n_anchors, 4, device=device))
                fg_mask_list.append(torch.zeros(n_anchors, dtype=torch.bool, device=device))
                continue

            gt_bboxes_xyxy = gt[:, 2:6]
            gt_bboxes = torch.zeros_like(gt_bboxes_xyxy)
            gt_bboxes[:, 0] = (gt_bboxes_xyxy[:, 0] + gt_bboxes_xyxy[:, 2]) / 2
            gt_bboxes[:, 1] = (gt_bboxes_xyxy[:, 1] + gt_bboxes_xyxy[:, 3]) / 2
            gt_bboxes[:, 2] = gt_bboxes_xyxy[:, 2] - gt_bboxes_xyxy[:, 0]
            gt_bboxes[:, 3] = gt_bboxes_xyxy[:, 3] - gt_bboxes_xyxy[:, 1]
            gt_labels = gt[:, 1].long()
            n_gt = gt_bboxes.shape[0]

            gt_bboxes_batch = gt_bboxes.unsqueeze(0)
            gt_labels_batch = gt_labels.unsqueeze(0)
            mask_gt = torch.ones(1, n_gt, dtype=torch.bool, device=device)

            tl, ts, tb, fm = self.assigner(
                pred_scores[b:b+1],
                pred_bboxes_abs[b:b+1].detach(),
                anchor_points.unsqueeze(0),
                stride_tensor.unsqueeze(0),
                gt_labels_batch,
                gt_bboxes_batch,
                mask_gt,
            )
            target_labels_list.append(tl.squeeze(0).long())
            target_scores_list.append(ts.squeeze(0))
            target_bboxes_list.append(tb.squeeze(0))
            fg_mask_list.append(fm.squeeze(0))

        target_labels = torch.stack(target_labels_list)
        target_scores = torch.stack(target_scores_list)
        target_bboxes = torch.stack(target_bboxes_list)
        fg_mask = torch.stack(fg_mask_list)

        num_fg = fg_mask.sum().clamp(min=1).item()

        loss_cls = self._calc_cls_loss(pred_scores, target_labels, target_scores, fg_mask)

        loss_box, loss_dfl = self._calc_box_loss(
            pred_bboxes_for_loss, pred_raw_dist, target_bboxes, fg_mask, anchor_points, stride_tensor
        )

        loss_feat_align = self._calc_feat_align_loss(cls_preds)

        for name, val in [('cls', loss_cls), ('box', loss_box), ('dfl', loss_dfl), ('feat', loss_feat_align)]:
            if torch.isnan(val) or torch.isinf(val):
                return torch.tensor(0.0, device=device, requires_grad=True), {
                    'cls_loss': 0.0, 'box_loss': 0.0, 'dfl_loss': 0.0,
                    'feat_align_loss': 0.0, 'num_fg': 0,
                }

        total_loss = (
            self.cls_weight * loss_cls
            + self.box_weight * loss_box
            + self.dfl_weight * loss_dfl
            + self.feat_align_weight * loss_feat_align
        )

        return total_loss, {
            'cls_loss': loss_cls.item(),
            'box_loss': loss_box.item(),
            'dfl_loss': loss_dfl.item(),
            'feat_align_loss': loss_feat_align.item(),
            'num_fg': int(num_fg),
        }

    def _calc_cls_loss(self, pred_scores, target_labels, target_scores, fg_mask):
        loss = self.bce_cls(pred_scores, target_scores).sum(dim=-1)
        if fg_mask.any():
            fg_loss = loss[fg_mask].mean()
            bg_loss = loss[~fg_mask].mean() if (~fg_mask).any() else torch.tensor(0.0, device=loss.device)
            return fg_loss + 0.5 * bg_loss
        return loss.mean()

    def _calc_box_loss(self, pred_bboxes, pred_dist, target_bboxes, fg_mask, anchor_points, stride_tensor):
        if not fg_mask.any():
            return torch.tensor(0.0, device=pred_bboxes.device), torch.tensor(0.0, device=pred_bboxes.device)

        pred_boxes_fg = pred_bboxes[fg_mask]
        target_boxes_fg = target_bboxes[fg_mask]

        iou = _bbox_iou(pred_boxes_fg, target_boxes_fg, iou_type='ciou')
        loss_box = (1.0 - iou).mean()

        target_ltrb = self._bbox_to_ltrb(target_boxes_fg, anchor_points, stride_tensor, fg_mask)
        pred_dist_fg = pred_dist[fg_mask]
        loss_dfl = self._dfl_loss(pred_dist_fg, target_ltrb)

        return loss_box, loss_dfl

    @staticmethod
    def _bbox_to_ltrb(target_bboxes, anchor_points, stride_tensor, fg_mask):
        target_cxy = target_bboxes[:, :2]
        target_wh = target_bboxes[:, 2:]

        bs = fg_mask.shape[0]
        anchor_expanded = anchor_points.unsqueeze(0).expand(bs, -1, -1)
        stride_expanded = stride_tensor.unsqueeze(0).expand(bs, -1, -1)

        anchor_fg = anchor_expanded[fg_mask] * stride_expanded[fg_mask]

        lt = anchor_fg - (target_cxy - target_wh / 2)
        rb = (target_cxy + target_wh / 2) - anchor_fg
        ltrb = torch.cat([lt, rb], dim=-1)
        ltrb = ltrb / stride_expanded[fg_mask]
        ltrb = ltrb.clamp(min=0)

        return ltrb

    def _dfl_loss(self, pred_dist, target_ltrb):
        if pred_dist.numel() == 0:
            return torch.tensor(0.0, device=pred_dist.device)

        b, _ = pred_dist.shape
        pred_dist = pred_dist.reshape(b, 4, self.reg_max)
        target_ltrb = target_ltrb.clamp(min=0, max=self.reg_max - 1.01)

        target_left = target_ltrb.long()
        target_right = target_left + 1
        weight_right = target_ltrb - target_left.float()
        weight_left = 1.0 - weight_right

        target_left = target_left.clamp(min=0, max=self.reg_max - 1)
        target_right = target_right.clamp(min=0, max=self.reg_max - 1)

        loss_left = F.cross_entropy(
            pred_dist.reshape(-1, self.reg_max),
            target_left.reshape(-1),
            reduction='none',
        ).reshape(b, 4) * weight_left

        loss_right = F.cross_entropy(
            pred_dist.reshape(-1, self.reg_max),
            target_right.reshape(-1),
            reduction='none',
        ).reshape(b, 4) * weight_right

        return (loss_left + loss_right).mean()

    def _calc_feat_align_loss(self, cls_preds):
        """Compare class probability distribution across adjacent FPN levels."""
        if len(cls_preds) < 2:
            return torch.tensor(0.0, device=cls_preds[0].device)

        total_loss = torch.tensor(0.0, device=cls_preds[0].device)
        count = 0

        for i in range(len(cls_preds) - 1):
            # Average class probability across spatial dimensions
            p_low = cls_preds[i].sigmoid().mean(dim=[2, 3])   # (B, num_classes)
            p_high = cls_preds[i + 1].sigmoid().mean(dim=[2, 3])  # (B, num_classes)

            # KL divergence: should be similar across adjacent levels
            eps = 1e-7
            kl = ((p_low + eps) * ((p_low + eps) / (p_high + eps)).log()).sum(dim=1)
            total_loss += kl.mean()
            count += 1

        return total_loss / max(count, 1)
