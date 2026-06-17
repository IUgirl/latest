"""
Compare training experiments.
Reads checkpoint metadata and TensorBoard logs to compare runs.
"""
import os
import sys
import yaml
import json
import argparse
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def find_experiments(weights_dir):
    """Find all experiment directories with checkpoints."""
    weights_dir = Path(weights_dir)
    if not weights_dir.is_absolute():
        weights_dir = PROJECT_ROOT / weights_dir

    experiments = []
    for exp_dir in weights_dir.iterdir():
        if not exp_dir.is_dir():
            continue
        best_model = exp_dir / 'best_model.pth'
        config_file = exp_dir / 'config.yaml'
        if best_model.exists():
            experiments.append({
                'name': exp_dir.name,
                'path': str(exp_dir),
                'has_config': config_file.exists(),
            })
    return experiments


def load_experiment_info(exp_dir):
    """Load experiment info from checkpoint and config."""
    exp_dir = Path(exp_dir)
    info = {'name': exp_dir.name}

    # Load config
    config_file = exp_dir / 'config.yaml'
    if config_file.exists():
        with open(config_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        info['config'] = config
        info['experiment'] = config.get('experiment', {})

    # Load best model metadata
    best_model = exp_dir / 'best_model.pth'
    if best_model.exists():
        import torch
        try:
            ckpt = torch.load(str(best_model), map_location='cpu', weights_only=True)
            info['best_epoch'] = ckpt.get('epoch', 'N/A')
            info['best_val_loss'] = ckpt.get('val_loss', 'N/A')
            info['metrics'] = ckpt.get('metrics', {})
        except Exception as e:
            info['load_error'] = str(e)

    return info


def compare_experiments(weights_dir, output_format='table'):
    experiments = find_experiments(weights_dir)

    if not experiments:
        print(f"No experiments found in {weights_dir}")
        return

    print(f"\n{'='*80}")
    print(f"  Experiment Comparison")
    print(f"  Directory: {weights_dir}")
    print(f"  Found: {len(experiments)} experiments")
    print(f"{'='*80}\n")

    all_info = []
    for exp in experiments:
        info = load_experiment_info(exp['path'])
        all_info.append(info)

    if output_format == 'table':
        # Table format
        header = f"{'Experiment':<25} {'Epochs':>6} {'Best':>6} {'Val Loss':>10} {'Train Loss':>10} {'mAP*':>8}"
        print(header)
        print('-' * len(header))

        for info in all_info:
            name = info['name'][:24]
            best_epoch = info.get('best_epoch', 'N/A')
            metrics = info.get('metrics', {})
            val_loss = info.get('best_val_loss', 'N/A')
            train_loss = metrics.get('train_loss', 'N/A')

            val_str = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else str(val_loss)
            train_str = f"{train_loss:.4f}" if isinstance(train_loss, (int, float)) else str(train_loss)

            print(f"{name:<25} {str(best_epoch):>6} {'*' if val_loss == min(i.get('best_val_loss', float('inf')) for i in all_info if isinstance(i.get('best_val_loss'), (int, float))) else '':>6} {val_str:>10} {train_str:>10}")

        # Print detailed metrics for each
        for info in all_info:
            print(f"\n--- {info['name']} ---")
            metrics = info.get('metrics', {})
            if metrics:
                for k, v in metrics.items():
                    if isinstance(v, float):
                        print(f"  {k}: {v:.4f}")
                    else:
                        print(f"  {k}: {v}")

            config = info.get('config', {})
            if config:
                model_cfg = config.get('model', {})
                loss_cfg = config.get('loss', {})
                print(f"  Classes: {model_cfg.get('num_classes', 'N/A')}")
                print(f"  CBAM: {model_cfg.get('use_cbam', 'N/A')}, Swin: {model_cfg.get('use_swin', 'N/A')}")
                print(f"  Loss weights: cls={loss_cfg.get('cls_weight')}, box={loss_cfg.get('box_weight')}, "
                      f"dfl={loss_cfg.get('dfl_weight')}, feat={loss_cfg.get('feat_align_weight')}")

    elif output_format == 'json':
        print(json.dumps(all_info, indent=2, default=str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare training experiments')
    parser.add_argument('--dir', type=str, default='weights', help='Weights directory')
    parser.add_argument('--format', type=str, choices=['table', 'json'], default='table')
    args = parser.parse_args()
    compare_experiments(args.dir, args.format)
