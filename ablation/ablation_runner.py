import os
import sys
import json
import yaml
import time
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models import YOLOv11FoodDetection
from data.food_dataset import FoodDataset
from data.augmentation import get_train_augmentation, get_val_augmentation
from losses.food_loss import FoodDetectionLoss
from scripts.evaluate import evaluate_model_multi_iou


# 消融实验配置 —— 与论文表3-4的5组实验结构对齐
# Config 1: 标准YOLOv11 backbone（无EfficientNet, 无CBAM, 无Swin, 标准Loss）
# Config 2: 仅替换backbone为EfficientNet-B2
# Config 3: EfficientNet-B2 + CBAM注意力
# Config 4: EfficientNet-B2 + CBAM + Swin Transformer
# Config 5: 完整模型（+ FoodDetectionLoss自定义损失）
ABLATION_CONFIGS = {
    'yolov11_baseline': {
        'name': 'Baseline YOLOv11 (Standard Backbone)',
        'backbone_type': 'yolov11_csp',
        'use_cbam': False,
        'use_swin': False,
        'use_custom_loss': False,
    },
    'effnet_b2': {
        'name': '+ EfficientNet-B2',
        'backbone_type': 'efficientnet_b2',
        'use_cbam': False,
        'use_swin': False,
        'use_custom_loss': False,
    },
    'effnet_cbam': {
        'name': '+ EfficientNet-B2 + CBAM',
        'backbone_type': 'efficientnet_b2',
        'use_cbam': True,
        'use_swin': False,
        'use_custom_loss': False,
    },
    'effnet_cbam_swin': {
        'name': '+ EfficientNet-B2 + CBAM + Swin Transformer',
        'backbone_type': 'efficientnet_b2',
        'use_cbam': True,
        'use_swin': True,
        'use_custom_loss': False,
    },
    'full': {
        'name': 'Full Model (+ FoodDetectionLoss)',
        'backbone_type': 'efficientnet_b2',
        'use_cbam': True,
        'use_swin': True,
        'use_custom_loss': True,
    },
}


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


def build_dataloader(config, split='train'):
    data_cfg = config['data']
    if split == 'train':
        base_path = data_cfg['train_path']
        img_dir = os.path.join(base_path, 'images')
        label_dir = os.path.join(base_path, 'labels')
        transform = get_train_augmentation(config['model']['img_size'])
        batch_size = data_cfg['batch_size']
        shuffle = True
    elif split == 'val':
        base_path = data_cfg['val_path']
        img_dir = os.path.join(base_path, 'images')
        label_dir = os.path.join(base_path, 'labels')
        transform = get_val_augmentation(config['model']['img_size'])
        batch_size = data_cfg['batch_size']
        shuffle = False
    else:
        base_path = data_cfg['test_path']
        img_dir = os.path.join(base_path, 'images')
        label_dir = os.path.join(base_path, 'labels')
        transform = get_val_augmentation(config['model']['img_size'])
        batch_size = data_cfg['batch_size']
        shuffle = False

    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}\n"
                                f"Please download the dataset first:\n"
                                f"  python scripts/download_dataset.py --preset vegetables --api-key YOUR_KEY")

    dataset = FoodDataset(
        img_dir=img_dir,
        label_dir=label_dir,
        class_names=config['classes'],
        transform=transform,
        img_size=config['model']['img_size'],
    )

    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=0, collate_fn=FoodDataset.collate_fn,
        pin_memory=True, drop_last=(split == 'train'),
    )


def train_ablation(config, ablation_cfg, output_dir, max_epochs=30):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_loader = build_dataloader(config, 'train')
    val_loader = build_dataloader(config, 'val')

    model = YOLOv11FoodDetection(
        num_classes=config['model']['num_classes'],
        backbone_type=ablation_cfg.get('backbone_type', 'efficientnet_b2'),
        backbone_pretrained=ablation_cfg.get('backbone_pretrained', True),
        use_cbam=ablation_cfg['use_cbam'],
        use_swin=ablation_cfg['use_swin'],
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(params, lr=config['optimizer']['lr'], weight_decay=config['optimizer'].get('weight_decay', 5e-4))

    warmup_epochs = config['scheduler'].get('warmup_epochs', 3)
    warmup_steps = warmup_epochs * len(train_loader)
    total_steps = max_epochs * len(train_loader)
    warmup_scheduler = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5)
    scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

    if ablation_cfg.get('use_custom_loss', True):
        loss_fn = FoodDetectionLoss(
            num_classes=config['model']['num_classes'],
            cls_weight=config['loss'].get('cls_weight', 1.0),
            box_weight=config['loss'].get('box_weight', 2.0),
            dfl_weight=config['loss'].get('dfl_weight', 0.5),
            feat_align_weight=config['loss'].get('feat_align_weight', 0.2),
            assigner_topk=config['loss'].get('assigner_topk', 13),
        )
    else:
        loss_fn = FoodDetectionLoss(
            num_classes=config['model']['num_classes'],
            cls_weight=1.0,
            box_weight=2.0,
            dfl_weight=0.5,
            feat_align_weight=0.0,
            assigner_topk=13,
        )

    best_val_loss = float('inf')
    patience = config['training'].get('patience', 15)
    patience_counter = 0
    history = []

    ckpt_path = output_dir / 'best_model.pth'

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss = 0
        n_batches = 0
        epoch_start = time.time()

        for batch_idx, (imgs, targets) in enumerate(train_loader):
            imgs = imgs.to(device)
            targets = targets.to(device)

            cls_outputs, reg_outputs = model(imgs)
            loss, loss_dict = loss_fn(cls_outputs, reg_outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            n_batches += 1

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"  Epoch {epoch}/{max_epochs} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

        val_loss, val_cls, val_box = _evaluate_loss(model, val_loader, loss_fn, device)
        epoch_time = time.time() - epoch_start

        avg_train_loss = train_loss / max(n_batches, 1)
        history.append({
            'epoch': epoch,
            'train_loss': avg_train_loss,
            'val_loss': val_loss,
        })

        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': epoch}, str(ckpt_path))
            improved = " [Saved]"
        else:
            patience_counter += 1

        print(f"  Epoch {epoch}/{max_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Time: {epoch_time:.1f}s | Patience: {patience_counter}/{patience}{improved}", flush=True)

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}", flush=True)
            break

    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])

    # Evaluate with multi-IoU metrics
    overall, class_metrics = evaluate_model_multi_iou(
        model, val_loader, config['model']['num_classes'], config['classes'],
        device=device,
    )

    return {
        'ablation_name': ablation_cfg['name'],
        'config': {k: v for k, v in ablation_cfg.items() if k != 'name'},
        'overall_metrics': overall,
        'per_class_metrics': class_metrics,
        'best_val_loss': best_val_loss,
        'epochs_trained': len(history),
        'training_history': history,
    }


def _evaluate_loss(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    n = 0
    with torch.no_grad():
        for imgs, targets in val_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)
            cls_out, reg_out = model(imgs)
            loss, _ = loss_fn(cls_out, reg_out, targets)
            total_loss += loss.item()
            n += 1
    return total_loss / max(n, 1), 0, 0


def plot_ablation_comparison(all_results, output_dir):
    """Generate comparison bar charts and training curves."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available, skipping plots", flush=True)
        return

    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    config_names = [r['ablation_name'] for r in all_results]
    short_names = []
    for name in config_names:
        if 'Baseline' in name:
            short_names.append('YOLOv11')
        elif 'CBAM' in name and 'Swin' not in name:
            short_names.append('+CBAM')
        elif 'Swin' in name:
            short_names.append('+Swin')
        elif 'EfficientNet' in name:
            short_names.append('+EffNet-B2')
        elif 'Full' in name:
            short_names.append('Full\n(+Loss)')
        else:
            short_names.append(name[:12])

    # ---- Plot 1: mAP comparison bar chart ----
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(all_results))
    width = 0.25

    map50 = [r['overall_metrics']['mAP@0.5'] for r in all_results]
    map75 = [r['overall_metrics']['mAP@0.75'] for r in all_results]
    map5095 = [r['overall_metrics']['mAP@0.5:0.95'] for r in all_results]

    bars1 = ax.bar(x - width, map50, width, label='mAP@0.5', color='#4CAF50')
    bars2 = ax.bar(x, map75, width, label='mAP@0.75', color='#2196F3')
    bars3 = ax.bar(x + width, map5095, width, label='mAP@0.5:0.95', color='#FF9800')

    ax.set_xlabel('Ablation Configuration', fontsize=12)
    ax.set_ylabel('mAP', fontsize=12)
    ax.set_title('Ablation Study: mAP Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(max(map50), max(map75), max(map5095)) * 1.2 + 0.01)
    ax.grid(axis='y', alpha=0.3)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0.001:
                ax.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    fig.savefig(str(output_dir / 'ablation_map_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: ablation_map_comparison.png", flush=True)

    # ---- Plot 2: Precision / Recall / F1 bar chart ----
    fig, ax = plt.subplots(figsize=(10, 6))
    precisions = [r['overall_metrics']['Precision'] for r in all_results]
    recalls = [r['overall_metrics']['Recall'] for r in all_results]
    f1s = [r['overall_metrics']['F1'] for r in all_results]

    bars1 = ax.bar(x - width, precisions, width, label='Precision', color='#4CAF50')
    bars2 = ax.bar(x, recalls, width, label='Recall', color='#2196F3')
    bars3 = ax.bar(x + width, f1s, width, label='F1', color='#FF9800')

    ax.set_xlabel('Ablation Configuration', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Ablation Study: Precision / Recall / F1', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0.001:
                ax.annotate(f'{height:.3f}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    fig.savefig(str(output_dir / 'ablation_prf_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: ablation_prf_comparison.png", flush=True)

    # ---- Plot 3: Training loss curves ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, result in enumerate(all_results):
        ax = axes[idx]
        history = result['training_history']
        if not history:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(short_names[idx])
            continue

        epochs = [h['epoch'] for h in history]
        train_losses = [h['train_loss'] for h in history]
        val_losses = [h['val_loss'] for h in history]

        ax.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=1.5)
        ax.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=1.5)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(short_names[idx], fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    # Hide the 6th subplot if only 5 configs
    if len(all_results) < 6:
        axes[5].set_visible(False)

    fig.suptitle('Training Loss Curves', fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(str(output_dir / 'ablation_training_curves.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: ablation_training_curves.png", flush=True)

    # ---- Plot 4: Per-class AP heatmap (top 20 classes by target count) ----
    class_names = list(all_results[0]['per_class_metrics'].keys())
    # Sort by number of targets in the full model result
    full_result = all_results[-1]
    class_targets = [(c, full_result['per_class_metrics'][c].get('Targets', 0)) for c in class_names]
    class_targets.sort(key=lambda x: -x[1])
    top_classes = [c for c, _ in class_targets[:20]]

    fig, ax = plt.subplots(figsize=(14, 8))
    heatmap_data = np.zeros((len(all_results), len(top_classes)))
    for i, result in enumerate(all_results):
        for j, cls_name in enumerate(top_classes):
            heatmap_data[i, j] = result['per_class_metrics'][cls_name]['AP@0.5']

    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', vmin=0, vmax=max(0.5, heatmap_data.max()))
    ax.set_xticks(np.arange(len(top_classes)))
    ax.set_xticklabels(top_classes, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(np.arange(len(all_results)))
    ax.set_yticklabels(short_names, fontsize=10)
    ax.set_title('Per-class AP@0.5 Heatmap (Top 20 Classes)', fontsize=14, fontweight='bold')

    for i in range(len(all_results)):
        for j in range(len(top_classes)):
            val = heatmap_data[i, j]
            if val > 0.001:
                color = 'white' if val > heatmap_data.max() * 0.6 else 'black'
                ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=6, color=color)

    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    fig.savefig(str(output_dir / 'ablation_per_class_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: ablation_per_class_heatmap.png", flush=True)

    # ---- Plot 5: FPS comparison ----
    fig, ax = plt.subplots(figsize=(8, 5))
    fps_values = [r['overall_metrics']['FPS'] for r in all_results]
    colors = ['#4CAF50', '#2196F3', '#9C27B0', '#FF9800', '#F44336']
    bars = ax.bar(short_names, fps_values, color=colors[:len(all_results)])
    ax.set_ylabel('FPS', fontsize=12)
    ax.set_title('Inference Speed Comparison', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    for bar, val in zip(bars, fps_values):
        if val > 0:
            ax.annotate(f'{val:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, val),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    fig.savefig(str(output_dir / 'ablation_fps_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  Saved: ablation_fps_comparison.png", flush=True)


def run_ablation(config_path, output_dir='results/ablation', max_epochs=30):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for i, (key, ablation_cfg) in enumerate(ABLATION_CONFIGS.items(), 1):
        print(f"\n{'='*60}", flush=True)
        print(f"[{i}/{len(ABLATION_CONFIGS)}] Ablation: {ablation_cfg['name']}", flush=True)
        print(f"Backbone: {ablation_cfg.get('backbone_type', 'efficientnet_b2')}, CBAM: {ablation_cfg['use_cbam']}, Swin: {ablation_cfg['use_swin']}, CustomLoss: {ablation_cfg['use_custom_loss']}", flush=True)

        exp_dir = output_dir / key
        exp_dir.mkdir(parents=True, exist_ok=True)

        result = train_ablation(config, ablation_cfg, exp_dir, max_epochs=max_epochs)
        all_results.append(result)

        torch.cuda.empty_cache()

        with open(exp_dir / 'result.json', 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        m = result['overall_metrics']
        print(f"  Done. mAP@0.5={m['mAP@0.5']:.4f} | mAP@0.75={m['mAP@0.75']:.4f} | "
              f"mAP@0.5:0.95={m['mAP@0.5:0.95']:.4f} | Epochs: {result['epochs_trained']}", flush=True)

    # Generate report
    report_lines = []
    report_lines.append("=" * 100)
    report_lines.append("Ablation Study Results")
    report_lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("=" * 100)
    header = f"{'Config':<45} {'mAP@0.5':>9} {'mAP@0.75':>9} {'mAP@.5:.95':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FPS':>8}"
    report_lines.append(header)
    report_lines.append("-" * 100)

    for r in all_results:
        m = r['overall_metrics']
        report_lines.append(
            f"{r['ablation_name']:<45} {m['mAP@0.5']:>9.4f} {m['mAP@0.75']:>9.4f} "
            f"{m['mAP@0.5:0.95']:>10.4f} {m['Precision']:>10.4f} "
            f"{m['Recall']:>8.4f} {m['F1']:>8.4f} {m['FPS']:>8.1f}"
        )

    # Per-class detail for full model
    report_lines.append("")
    report_lines.append("=" * 100)
    report_lines.append("Per-class Metrics (Full Model)")
    report_lines.append("=" * 100)
    full_result = all_results[-1]
    per_class = full_result['per_class_metrics']
    report_lines.append(f"{'Class':<20} {'AP@0.5':>8} {'AP@0.75':>8} {'AP@.5:.95':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Targets':>8}")
    report_lines.append("-" * 100)

    sorted_classes = sorted(per_class.items(), key=lambda x: -x[1].get('Targets', 0))
    for cls_name, metrics in sorted_classes:
        report_lines.append(
            f"{cls_name:<20} {metrics['AP@0.5']:>8.4f} {metrics['AP@0.75']:>8.4f} "
            f"{metrics['AP@0.5:0.95']:>10.4f} {metrics['Precision']:>10.4f} "
            f"{metrics['Recall']:>8.4f} {metrics['F1']:>8.4f} {metrics['Targets']:>8d}"
        )

    report = '\n'.join(report_lines)
    print(f"\n{report}", flush=True)

    with open(output_dir / 'ablation_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    with open(output_dir / 'ablation_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Generate visualization plots
    print("\nGenerating visualization plots...", flush=True)
    plot_ablation_comparison(all_results, output_dir)

    print(f"\nAblation report saved to {output_dir}", flush=True)
    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/train_config.yaml')
    parser.add_argument('--output', type=str, default='results/ablation')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()
    run_ablation(args.config, args.output, args.epochs)
