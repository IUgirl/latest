import os
import sys
import yaml
import json
import time
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models import YOLOv11FoodDetection
from data.food_dataset import FoodDataset
from data.augmentation import get_val_augmentation


def load_config(config_path):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    data_cfg = config.get('data', {})
    for key in ['dataset_yaml', 'train_path', 'val_path', 'test_path']:
        val = data_cfg.get(key, '')
        if val and not Path(val).is_absolute():
            data_cfg[key] = str(PROJECT_ROOT / val)

    return config


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter + 1e-7
    return inter / union


def compute_ap(recall, precision):
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    indices = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])
    return ap


def collect_predictions(model, dataloader, device='cpu'):
    """Collect all predictions and ground truths from a dataloader."""
    model.eval()
    all_predictions = defaultdict(list)
    all_target_boxes = defaultdict(list)
    inference_times = []

    with torch.no_grad():
        for imgs, targets in dataloader:
            imgs = imgs.to(device)

            start_time = time.time()
            detections_raw = model.detect(imgs, conf_threshold=0.001, iou_threshold=0.6)
            elapsed = time.time() - start_time
            inference_times.append(elapsed / imgs.shape[0])

            for b in range(imgs.shape[0]):
                target_b = targets[targets[:, 0] == b]
                for t in target_b:
                    cls_id = int(t[1].item())
                    all_target_boxes[cls_id].append(t[2:6].cpu().numpy())

                if b < len(detections_raw):
                    det = detections_raw[b]
                    if det['scores'].numel() > 0:
                        scores_np = det['scores'].cpu().numpy()
                        class_np = det['class_ids'].cpu().numpy().astype(int)
                        boxes_np = det['boxes'].cpu().numpy()
                        for s, c, box in zip(scores_np, class_np, boxes_np):
                            all_predictions[int(c)].append({
                                'score': float(s),
                                'box': box,
                            })

    return all_predictions, all_target_boxes, inference_times


def compute_class_ap_at_iou(all_predictions, all_target_boxes, cls_id, iou_threshold):
    """Compute AP for a single class at a specific IoU threshold."""
    preds = sorted(all_predictions.get(cls_id, []), key=lambda x: -x['score'])
    target_boxes = all_target_boxes.get(cls_id, [])
    n_targets = len(target_boxes)

    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))
    matched_gt = set()

    for i, pred in enumerate(preds):
        pred_box = pred['box']
        pred_xyxy = np.array([
            pred_box[0] - pred_box[2] / 2, pred_box[1] - pred_box[3] / 2,
            pred_box[0] + pred_box[2] / 2, pred_box[1] + pred_box[3] / 2,
        ])

        best_iou = 0.0
        best_gt_idx = -1
        for gt_idx, gt_box in enumerate(target_boxes):
            if gt_idx in matched_gt:
                continue
            iou = compute_iou(pred_xyxy, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_iou >= iou_threshold and best_gt_idx >= 0:
            tp[i] = 1
            matched_gt.add(best_gt_idx)
        else:
            fp[i] = 1

    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)
    recall = tp_cumsum / max(n_targets, 1)
    precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-7)

    ap = compute_ap(recall, precision) if len(recall) > 0 else 0.0
    f1 = 2 * precision[-1] * recall[-1] / (precision[-1] + recall[-1] + 1e-7) if len(precision) > 0 else 0.0

    return {
        'AP': float(ap),
        'Precision': float(precision[-1]) if len(precision) > 0 else 0.0,
        'Recall': float(recall[-1]) if len(recall) > 0 else 0.0,
        'F1': float(f1),
        'Targets': int(n_targets),
    }


def evaluate_model(model, dataloader, num_classes, class_names, iou_threshold=0.5, device='cpu'):
    all_predictions, all_target_boxes, inference_times = collect_predictions(model, dataloader, device)

    class_metrics = {}
    all_aps = []
    all_precisions = []
    all_recalls = []

    for cls_id in range(num_classes):
        m = compute_class_ap_at_iou(all_predictions, all_target_boxes, cls_id, iou_threshold)
        class_metrics[class_names[cls_id]] = m
        all_aps.append(m['AP'])
        if m['Precision'] > 0 or m['Recall'] > 0:
            all_precisions.append(m['Precision'])
            all_recalls.append(m['Recall'])

    mAP = float(np.mean(all_aps)) if all_aps else 0.0
    avg_precision = float(np.mean(all_precisions)) if all_precisions else 0.0
    avg_recall = float(np.mean(all_recalls)) if all_recalls else 0.0
    avg_f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall + 1e-7)
    avg_inference_time = float(np.mean(inference_times)) if inference_times else 0.0

    overall = {
        'mAP@0.5': mAP,
        'Precision': avg_precision,
        'Recall': avg_recall,
        'F1': avg_f1,
        'Avg_Inference_Time_ms': avg_inference_time * 1000,
        'FPS': 1.0 / max(avg_inference_time, 1e-7),
    }

    return overall, class_metrics


def evaluate_model_multi_iou(model, dataloader, num_classes, class_names, device='cpu'):
    """Evaluate model at multiple IoU thresholds: 0.5, 0.75, and 0.5:0.95 (step 0.05)."""
    all_predictions, all_target_boxes, inference_times = collect_predictions(model, dataloader, device)

    iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    # Per-class AP at each IoU threshold
    per_class_ap = {}  # cls_name -> {iou: ap}
    for cls_id in range(num_classes):
        cls_name = class_names[cls_id]
        per_class_ap[cls_name] = {}
        for iou_th in iou_thresholds:
            m = compute_class_ap_at_iou(all_predictions, all_target_boxes, cls_id, iou_th)
            per_class_ap[cls_name][iou_th] = m['AP']

    # Overall mAP at each IoU threshold
    mAP_per_iou = {}
    for iou_th in iou_thresholds:
        aps = [per_class_ap[c][iou_th] for c in class_names]
        mAP_per_iou[iou_th] = float(np.mean(aps)) if aps else 0.0

    # Key metrics
    mAP50 = mAP_per_iou[0.5]
    mAP75 = mAP_per_iou[0.75]
    mAP50_95 = float(np.mean([mAP_per_iou[t] for t in iou_thresholds]))

    # Precision/Recall/F1 at IoU=0.5
    class_metrics_50 = {}
    all_precisions = []
    all_recalls = []
    for cls_id in range(num_classes):
        m = compute_class_ap_at_iou(all_predictions, all_target_boxes, cls_id, 0.5)
        class_metrics_50[class_names[cls_id]] = m
        if m['Precision'] > 0 or m['Recall'] > 0:
            all_precisions.append(m['Precision'])
            all_recalls.append(m['Recall'])

    avg_precision = float(np.mean(all_precisions)) if all_precisions else 0.0
    avg_recall = float(np.mean(all_recalls)) if all_recalls else 0.0
    avg_f1 = 2 * avg_precision * avg_recall / (avg_precision + avg_recall + 1e-7)
    avg_inference_time = float(np.mean(inference_times)) if inference_times else 0.0

    overall = {
        'mAP@0.5': mAP50,
        'mAP@0.75': mAP75,
        'mAP@0.5:0.95': mAP50_95,
        'Precision': avg_precision,
        'Recall': avg_recall,
        'F1': avg_f1,
        'Avg_Inference_Time_ms': avg_inference_time * 1000,
        'FPS': 1.0 / max(avg_inference_time, 1e-7),
    }

    per_class = {}
    for cls_name in class_names:
        per_class[cls_name] = {
            'AP@0.5': per_class_ap[cls_name][0.5],
            'AP@0.75': per_class_ap[cls_name][0.75],
            'AP@0.5:0.95': float(np.mean([per_class_ap[cls_name][t] for t in iou_thresholds])),
            'Precision': class_metrics_50[cls_name]['Precision'],
            'Recall': class_metrics_50[cls_name]['Recall'],
            'F1': class_metrics_50[cls_name]['F1'],
            'Targets': class_metrics_50[cls_name]['Targets'],
        }

    return overall, per_class


def run_evaluation(config_path, weights_path, output_dir='results'):
    config = load_config(config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = YOLOv11FoodDetection(
        num_classes=config['model']['num_classes'],
        backbone_type=config['model'].get('backbone_type', 'efficientnet_b2'),
        backbone_pretrained=False,
        use_cbam=config['model'].get('use_cbam', True),
        use_swin=config['model'].get('use_swin', True),
    ).to(device)

    checkpoint = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from {weights_path} (epoch {checkpoint.get('epoch', 'N/A')})")

    test_img_dir = os.path.join(config['data']['test_path'], 'images')
    test_label_dir = os.path.join(config['data']['test_path'], 'labels')

    transform = get_val_augmentation(config['model']['img_size'])
    test_dataset = FoodDataset(
        img_dir=test_img_dir,
        label_dir=test_label_dir,
        class_names=config['classes'],
        transform=transform,
        img_size=config['model']['img_size'],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['data']['batch_size'],
        shuffle=False,
        num_workers=0,
        collate_fn=FoodDataset.collate_fn,
    )

    print(f"Test samples: {len(test_dataset)}")
    overall, class_metrics = evaluate_model(
        model, test_loader, config['model']['num_classes'],
        config['classes'], device=device,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("Overall Metrics:")
    for k, v in overall.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\nPer-class Metrics:")
    print(f"{'Class':<15} {'AP':>8} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("-" * 55)
    for cls_name, metrics in class_metrics.items():
        print(f"{cls_name:<15} {metrics['AP']:>8.4f} {metrics['Precision']:>10.4f} {metrics['Recall']:>8.4f} {metrics['F1']:>8.4f}")

    report = {'overall': overall, 'per_class': class_metrics}
    with open(output_dir / 'evaluation_report.json', 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved to {output_dir / 'evaluation_report.json'}")

    return overall, class_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train_config.yaml')
    parser.add_argument('--weights', type=str, default='weights/best_model.pth')
    parser.add_argument('--output', type=str, default='results')
    args = parser.parse_args()
    run_evaluation(args.config, args.weights, args.output)
