import os
import sys
import yaml
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models import YOLOv11FoodDetection
from data.food_dataset import FoodDataset
from data.augmentation import get_train_augmentation, get_val_augmentation
from losses.food_loss import FoodDetectionLoss
from collections import defaultdict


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

    for key in ['checkpoint_dir', 'log_dir']:
        val = config.get('training', {}).get(key, '')
        if val and not Path(val).is_absolute():
            config['training'][key] = str(PROJECT_ROOT / val)

    return config


def build_dataloader(config, split='train'):
    data_cfg = config['data']
    dataset_yaml = data_cfg.get('dataset_yaml', '')

    if dataset_yaml and os.path.exists(dataset_yaml):
        transform = get_train_augmentation(config['model']['img_size']) if split == 'train' \
            else get_val_augmentation(config['model']['img_size'])
        dataset = FoodDataset.from_yaml(
            data_yaml_path=dataset_yaml,
            split=split,
            transform=transform,
            img_size=config['model']['img_size'],
        )
        batch_size = data_cfg['batch_size']
        shuffle = (split == 'train')
    else:
        if split == 'train':
            img_dir = os.path.join(data_cfg['train_path'], 'images')
            label_dir = os.path.join(data_cfg['train_path'], 'labels')
            transform = get_train_augmentation(config['model']['img_size'])
            batch_size = data_cfg['batch_size']
            shuffle = True
        else:
            img_dir = os.path.join(data_cfg['val_path'], 'images')
            label_dir = os.path.join(data_cfg['val_path'], 'labels')
            transform = get_val_augmentation(config['model']['img_size'])
            batch_size = data_cfg['batch_size']
            shuffle = False

        dataset = FoodDataset(
            img_dir=img_dir,
            label_dir=label_dir,
            class_names=config['classes'],
            transform=transform,
            img_size=config['model']['img_size'],
        )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=data_cfg.get('num_workers', 4),
        collate_fn=FoodDataset.collate_fn,
        pin_memory=True,
        drop_last=(split == 'train'),
    )
    return loader


def build_model(config):
    model_cfg = config['model']
    model = YOLOv11FoodDetection(
        num_classes=model_cfg['num_classes'],
        backbone_type=model_cfg.get('backbone_type', 'efficientnet_b2'),
        backbone_pretrained=model_cfg.get('backbone_pretrained', True),
        use_cbam=model_cfg.get('use_cbam', True),
        use_swin=model_cfg.get('use_swin', True),
    )
    return model


def build_optimizer(config, model):
    opt_cfg = config['optimizer']
    params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'bias' in name:
            params.append({'params': [param], 'weight_decay': 0.0})
        else:
            params.append({'params': [param], 'weight_decay': opt_cfg.get('weight_decay', 0.0005)})

    opt_type = opt_cfg.get('type', 'AdamW')
    if opt_type == 'SGD':
        optimizer = torch.optim.SGD(
            params,
            lr=opt_cfg['lr'],
            momentum=opt_cfg.get('momentum', 0.937),
            weight_decay=opt_cfg.get('weight_decay', 0.0005),
        )
    else:
        optimizer = AdamW(
            params,
            lr=opt_cfg['lr'],
            betas=(opt_cfg.get('momentum', 0.937), 0.999),
        )
    return optimizer


def build_scheduler(config, optimizer, steps_per_epoch):
    sched_cfg = config['scheduler']
    total_epochs = config['training']['epochs']
    warmup_epochs = sched_cfg.get('warmup_epochs', 3)
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=sched_cfg.get('min_lr', 1e-5),
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )
    return scheduler


def evaluate(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0
    total_cls_loss = 0
    total_box_loss = 0
    total_dfl_loss = 0
    total_feat_loss = 0
    num_batches = 0
    nan_count = 0
    zero_fg_count = 0

    with torch.no_grad():
        for imgs, targets in val_loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            try:
                cls_outputs, reg_outputs = model(imgs)
                loss, loss_dict = loss_fn(cls_outputs, reg_outputs, targets)

                if torch.isnan(loss) or torch.isinf(loss):
                    nan_count += 1
                    continue

                if loss_dict.get('num_fg', 0) == 0:
                    zero_fg_count += 1

                total_loss += loss.item()
                total_cls_loss += loss_dict['cls_loss']
                total_box_loss += loss_dict['box_loss']
                total_dfl_loss += loss_dict.get('dfl_loss', 0)
                total_feat_loss += loss_dict.get('feat_align_loss', 0)
                num_batches += 1
            except RuntimeError as e:
                nan_count += 1
                print(f"  [VAL] Batch error: {e}")

    avg_loss = total_loss / max(num_batches, 1)
    avg_cls = total_cls_loss / max(num_batches, 1)
    avg_box = total_box_loss / max(num_batches, 1)
    avg_dfl = total_dfl_loss / max(num_batches, 1)
    avg_feat = total_feat_loss / max(num_batches, 1)

    if nan_count > 0:
        print(f"  [VAL] WARNING: {nan_count} batches had NaN/Inf or errors")
    if zero_fg_count > max(num_batches, 1) * 0.5:
        print(f"  [VAL] WARNING: {zero_fg_count}/{max(num_batches, 1)} batches had 0 foreground matches (model may have diverged)")

    return avg_loss, avg_cls, avg_box, avg_dfl, avg_feat


def compute_map(model, val_loader, num_classes, device, iou_threshold=0.5, conf_threshold=0.001):
    """Compute mAP@0.5 on validation set."""
    model.eval()
    all_predictions = defaultdict(list)
    all_target_boxes = defaultdict(list)

    with torch.no_grad():
        for imgs, targets in val_loader:
            imgs = imgs.to(device)
            detections_raw = model.detect(imgs, conf_threshold=conf_threshold, iou_threshold=0.6)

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
                            all_predictions[int(c)].append({'score': float(s), 'box': box})

    # Compute AP per class
    aps = []
    for cls_id in range(num_classes):
        preds = sorted(all_predictions.get(cls_id, []), key=lambda x: -x['score'])
        targets = all_target_boxes.get(cls_id, [])
        n_targets = len(targets)

        if n_targets == 0:
            continue

        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        matched = set()

        for i, pred in enumerate(preds):
            pb = pred['box']
            pred_xyxy = [pb[0]-pb[2]/2, pb[1]-pb[3]/2, pb[0]+pb[2]/2, pb[1]+pb[3]/2]
            best_iou, best_idx = 0.0, -1
            for gi, gt in enumerate(targets):
                if gi in matched:
                    continue
                x1 = max(pred_xyxy[0], gt[0])
                y1 = max(pred_xyxy[1], gt[1])
                x2 = min(pred_xyxy[2], gt[2])
                y2 = min(pred_xyxy[3], gt[3])
                inter = max(0, x2-x1) * max(0, y2-y1)
                area1 = (pred_xyxy[2]-pred_xyxy[0]) * (pred_xyxy[3]-pred_xyxy[1])
                area2 = (gt[2]-gt[0]) * (gt[3]-gt[1])
                iou = inter / (area1 + area2 - inter + 1e-7)
                if iou > best_iou:
                    best_iou, best_idx = iou, gi
            if best_iou >= iou_threshold and best_idx >= 0:
                tp[i] = 1
                matched.add(best_idx)
            else:
                fp[i] = 1

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / n_targets
        precision = tp_cum / (tp_cum + fp_cum + 1e-7)
        recall = np.concatenate(([0.0], recall, [1.0]))
        precision = np.concatenate(([0.0], precision, [0.0]))
        for j in range(len(precision)-1, 0, -1):
            precision[j-1] = max(precision[j-1], precision[j])
        indices = np.where(recall[1:] != recall[:-1])[0]
        ap = np.sum((recall[indices+1] - recall[indices]) * precision[indices+1])
        aps.append(ap)

    return float(np.mean(aps)) if aps else 0.0


def train(config_path, experiment_name=None):
    config = load_config(config_path)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Experiment naming
    from datetime import datetime
    if experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_name = f"exp_{timestamp}"

    print(f"{'='*60}")
    print(f"  Experiment: {experiment_name}")
    print(f"  Device: {device}")
    print(f"  Project root: {PROJECT_ROOT}")
    print(f"{'='*60}")

    train_loader = build_dataloader(config, 'train')
    val_loader = build_dataloader(config, 'val')

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    if len(val_loader.dataset) == 0:
        print("WARNING: Validation dataset is empty! val_loss will be 0.")
        print(f"  val_path: {config['data'].get('val_path', 'N/A')}")
        print(f"  dataset_yaml: {config['data'].get('dataset_yaml', 'N/A')}")

    model = build_model(config).to(device)
    optimizer = build_optimizer(config, model)
    scheduler = build_scheduler(config, optimizer, len(train_loader))
    loss_fn = FoodDetectionLoss(
        num_classes=config['model']['num_classes'],
        cls_weight=config['loss'].get('cls_weight', 1.0),
        box_weight=config['loss'].get('box_weight', 2.0),
        dfl_weight=config['loss'].get('dfl_weight', 0.5),
        feat_align_weight=config['loss'].get('feat_align_weight', 0.2),
        assigner_topk=config['loss'].get('assigner_topk', 13),
    )

    base_ckpt_dir = Path(config['training']['checkpoint_dir'])
    ckpt_dir = base_ckpt_dir / experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_log_dir = Path(config['training']['log_dir'])
    log_dir = base_log_dir / experiment_name
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    # Save experiment config
    import copy
    experiment_config = copy.deepcopy(config)
    experiment_config['experiment'] = {
        'name': experiment_name,
        'timestamp': datetime.now().isoformat(),
        'device': str(device),
    }
    with open(ckpt_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        yaml.dump(experiment_config, f, default_flow_style=False, allow_unicode=True)

    # Print config summary
    model_cfg = config.get('model', {})
    opt_cfg = config.get('optimizer', {})
    loss_cfg = config.get('loss', {})
    print(f"\nModel: {model_cfg.get('num_classes')} classes, img_size={model_cfg.get('img_size')}")
    print(f"  CBAM={model_cfg.get('use_cbam')}, Swin={model_cfg.get('use_swin')}")
    print(f"Optimizer: {opt_cfg.get('type', 'AdamW')}, lr={opt_cfg.get('lr')}")
    print(f"Loss: cls={loss_cfg.get('cls_weight', 1.0)}, box={loss_cfg.get('box_weight', 2.0)}, "
          f"dfl={loss_cfg.get('dfl_weight', 0.5)}, feat={loss_cfg.get('feat_align_weight', 0.2)}")
    print(f"Checkpoints: {ckpt_dir}")
    print(f"Logs: {log_dir}")
    print()

    best_val_loss = float('inf')
    patience_counter = 0
    patience = config['training'].get('patience', 15)
    save_interval = config['training'].get('save_interval', 5)
    epochs = config['training']['epochs']

    print(f"Training for {epochs} epochs")

    last_good_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0
        running_cls = 0
        running_box = 0
        running_dfl = 0
        running_feat = 0
        train_nan_count = 0
        train_zero_fg_count = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for batch_idx, (imgs, targets) in enumerate(pbar):
            imgs = imgs.to(device)
            targets = targets.to(device)

            try:
                cls_outputs, reg_outputs = model(imgs)
                loss, loss_dict = loss_fn(cls_outputs, reg_outputs, targets)

                if torch.isnan(loss) or torch.isinf(loss):
                    train_nan_count += 1
                    optimizer.zero_grad()
                    continue

                if loss_dict.get('num_fg', 0) == 0:
                    train_zero_fg_count += 1

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
                optimizer.step()
                scheduler.step()

                running_loss += loss.item()
                running_cls += loss_dict['cls_loss']
                running_box += loss_dict['box_loss']
                running_dfl += loss_dict.get('dfl_loss', 0)
                running_feat += loss_dict.get('feat_align_loss', 0)

                # Per-step TensorBoard logging (every 50 batches)
                global_step = (epoch - 1) * len(train_loader) + batch_idx
                if global_step % 50 == 0:
                    writer.add_scalar('loss_step/total', loss.item(), global_step)
                    writer.add_scalar('loss_step/cls', loss_dict['cls_loss'], global_step)
                    writer.add_scalar('loss_step/box', loss_dict['box_loss'], global_step)
                    writer.add_scalar('loss_step/dfl', loss_dict.get('dfl_loss', 0), global_step)
                    writer.add_scalar('loss_step/feat', loss_dict.get('feat_align_loss', 0), global_step)
                    writer.add_scalar('num_fg', loss_dict.get('num_fg', 0), global_step)
            except RuntimeError as e:
                train_nan_count += 1
                optimizer.zero_grad()
                if 'out of memory' in str(e).lower():
                    torch.cuda.empty_cache()
                    print(f"  [TRAIN] OOM at batch {batch_idx}, skipping")

            pbar.set_postfix({
                'loss': f"{running_loss / max(batch_idx + 1, 1):.4f}",
                'nan': train_nan_count,
                'lr': f"{optimizer.param_groups[0]['lr']:.6f}",
            })

        valid_batches = len(train_loader) - train_nan_count
        train_loss = running_loss / max(valid_batches, 1)
        train_cls = running_cls / max(valid_batches, 1)
        train_box = running_box / max(valid_batches, 1)
        train_dfl = running_dfl / max(valid_batches, 1)
        train_feat = running_feat / max(valid_batches, 1)

        if train_nan_count > 0:
            print(f"  [TRAIN] Skipped {train_nan_count}/{len(train_loader)} batches (NaN/Inf/error)")
        if train_zero_fg_count > len(train_loader) * 0.5:
            print(f"  [TRAIN] WARNING: {train_zero_fg_count}/{len(train_loader)} batches had 0 foreground matches!")

        val_loss, val_cls, val_box, val_dfl, val_feat = evaluate(model, val_loader, loss_fn, device)

        writer.add_scalars('loss/train', {
            'total': train_loss, 'cls': train_cls, 'box': train_box,
            'dfl': train_dfl, 'feat': train_feat,
        }, epoch)
        writer.add_scalars('loss/val', {
            'total': val_loss, 'cls': val_cls, 'box': val_box,
            'dfl': val_dfl, 'feat': val_feat,
        }, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # Compute mAP@0.5 every save_interval epochs
        map_score = None
        if epoch % save_interval == 0 or epoch == epochs:
            print(f"  Computing mAP@0.5...")
            map_score = compute_map(model, val_loader, config['model']['num_classes'], device)
            writer.add_scalar('metrics/mAP50', map_score, epoch)
            print(f"  mAP@0.5 = {map_score:.4f}")

        print(f"\nEpoch {epoch}: train_loss={train_loss:.4f} val_loss={val_loss:.4f}", end='')
        if map_score is not None:
            print(f" mAP50={map_score:.4f}", end='')
        print()
        print(f"  cls={train_cls:.4f} box={train_box:.4f} dfl={train_dfl:.4f} feat={train_feat:.4f}")

        is_diverged = (val_loss == 0.0 and len(val_loader.dataset) > 0 and epoch > 3) or \
                     (train_nan_count > len(train_loader) * 0.5)

        if is_diverged and last_good_state is not None:
            print(f"  [DIVERGE] Model diverged at epoch {epoch}! Rolling back to epoch {last_good_state['epoch']}")
            model.load_state_dict(last_good_state['model_state_dict'])
            optimizer.load_state_dict(last_good_state['optimizer_state_dict'])
            for pg in optimizer.param_groups:
                pg['lr'] *= 0.5
            for i, base_lr in enumerate(scheduler.base_lrs):
                scheduler.base_lrs[i] = base_lr * 0.5
            print(f"  [DIVERGE] Reduced LR to {optimizer.param_groups[0]['lr']:.6f}")
            best_val_loss = last_good_state['val_loss']
            continue

        if val_loss > 0 and not torch.isnan(torch.tensor(val_loss)):
            last_good_state = {
                'epoch': epoch,
                'model_state_dict': {k: v.clone() for k, v in model.state_dict().items()},
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
                'experiment': experiment_name,
                'metrics': {
                    'train_loss': train_loss,
                    'train_cls': train_cls,
                    'train_box': train_box,
                    'train_dfl': train_dfl,
                    'train_feat': train_feat,
                    'val_loss': val_loss,
                    'val_cls': val_cls,
                    'val_box': val_box,
                    'val_dfl': val_dfl,
                    'val_feat': val_feat,
                },
            }, str(ckpt_dir / 'best_model.pth'))
            print(f"  Saved best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
                break

        if epoch % save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'config': config,
                'experiment': experiment_name,
            }, str(ckpt_dir / f'epoch_{epoch}.pth'))

    writer.close()
    print(f"\nTraining complete. Best val_loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train YOLOv11 food detection model')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml')
    parser.add_argument('--name', type=str, default=None, help='Experiment name (default: auto-generated timestamp)')
    args = parser.parse_args()
    train(args.config, args.name)
