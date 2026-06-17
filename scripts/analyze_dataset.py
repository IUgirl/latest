"""
Dataset analysis and validation script.
Checks label format, class distribution, corrupted images, and dataset health.
"""
import os
import sys
import yaml
import argparse
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_config(config_path):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def validate_labels(label_dir, class_names, img_dir=None):
    """Validate all label files and return statistics."""
    label_dir = Path(label_dir)
    issues = []
    class_counts = Counter()
    box_areas = []
    total_boxes = 0
    empty_labels = 0
    invalid_labels = 0
    missing_images = 0

    label_files = list(label_dir.glob('*.txt'))
    if not label_files:
        issues.append(f"No label files found in {label_dir}")
        return issues, class_counts, box_areas, total_boxes, empty_labels, invalid_labels, missing_images

    for lf in label_files:
        # Check if corresponding image exists
        if img_dir is not None:
            img_dir = Path(img_dir)
            stem = lf.stem
            found = False
            for ext in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                if (img_dir / f"{stem}{ext}").exists():
                    found = True
                    break
            if not found:
                missing_images += 1
                issues.append(f"Missing image for label: {lf.name}")

        with open(lf, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if not lines or all(line.strip() == '' for line in lines):
            empty_labels += 1
            continue

        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 5:
                issues.append(f"{lf.name}:{line_num} - Expected >=5 values, got {len(parts)}: '{line}'")
                invalid_labels += 1
                continue

            try:
                cls_id = int(float(parts[0]))
                cx = float(parts[1])
                cy = float(parts[2])
                bw = float(parts[3])
                bh = float(parts[4])
            except ValueError as e:
                issues.append(f"{lf.name}:{line_num} - Parse error: {e}")
                invalid_labels += 1
                continue

            # Validate class ID
            if cls_id < 0 or cls_id >= len(class_names):
                issues.append(f"{lf.name}:{line_num} - Class ID {cls_id} out of range [0, {len(class_names)-1}]")
                invalid_labels += 1
                continue

            # Validate coordinates (YOLO format: normalized 0-1)
            if not (0 <= cx <= 1 and 0 <= cy <= 1):
                issues.append(f"{lf.name}:{line_num} - Center ({cx:.4f}, {cy:.4f}) out of [0,1]")
            if not (0 < bw <= 1 and 0 < bh <= 1):
                issues.append(f"{lf.name}:{line_num} - Size ({bw:.4f}, {bh:.4f}) invalid")

            class_counts[class_names[cls_id]] += 1
            box_areas.append(bw * bh)
            total_boxes += 1

    return issues, class_counts, box_areas, total_boxes, empty_labels, invalid_labels, missing_images


def check_image_integrity(img_dir, max_check=100):
    """Check for corrupted images."""
    import cv2
    img_dir = Path(img_dir)
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    img_files = [f for f in img_dir.iterdir() if f.suffix.lower() in img_exts]

    corrupted = []
    checked = 0
    for img_file in img_files:
        if checked >= max_check:
            break
        checked += 1
        img = cv2.imread(str(img_file))
        if img is None:
            corrupted.append(str(img_file))

    return corrupted, checked


def analyze_split(split_name, config, split_path):
    """Analyze a single dataset split."""
    print(f"\n{'='*60}")
    print(f"  Analyzing: {split_name}")
    print(f"  Path: {split_path}")
    print(f"{'='*60}")

    img_dir = Path(split_path) / 'images'
    label_dir = Path(split_path) / 'labels'
    class_names = config.get('classes', [])

    if not img_dir.exists():
        print(f"  ERROR: Image directory not found: {img_dir}")
        return None

    if not label_dir.exists():
        print(f"  ERROR: Label directory not found: {label_dir}")
        return None

    # Count images
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    img_files = [f for f in img_dir.iterdir() if f.suffix.lower() in img_exts]
    print(f"  Images: {len(img_files)}")

    # Validate labels
    issues, class_counts, box_areas, total_boxes, empty_labels, invalid_labels, missing_images = \
        validate_labels(label_dir, class_names, img_dir)

    print(f"  Labels: {len(list(label_dir.glob('*.txt')))}")
    print(f"  Total boxes: {total_boxes}")
    print(f"  Empty labels: {empty_labels}")
    print(f"  Invalid entries: {invalid_labels}")
    print(f"  Missing images: {missing_images}")

    # Class distribution
    if class_counts:
        print(f"\n  Class Distribution ({len(class_counts)} classes detected):")
        print(f"  {'Class':<25} {'Count':>6} {'%':>8}")
        print(f"  {'-'*42}")

        sorted_classes = sorted(class_counts.items(), key=lambda x: -x[1])
        for cls_name, count in sorted_classes:
            pct = count / total_boxes * 100 if total_boxes > 0 else 0
            bar = '#' * max(1, int(pct / 2))
            print(f"  {cls_name:<25} {count:>6} {pct:>7.1f}% {bar}")

        # Class balance analysis
        counts = list(class_counts.values())
        if len(counts) > 1:
            max_count = max(counts)
            min_count = min(counts)
            ratio = max_count / max(min_count, 1)
            print(f"\n  Class Balance:")
            print(f"    Max: {max_count}, Min: {min_count}, Ratio: {ratio:.1f}x")
            if ratio > 10:
                print(f"    WARNING: Severe class imbalance (>10x). Consider oversampling minority classes.")
            elif ratio > 5:
                print(f"    WARNING: Moderate class imbalance (>5x).")

            # Identify underrepresented classes
            mean_count = np.mean(counts)
            threshold = mean_count * 0.2
            under = [name for name, cnt in class_counts.items() if cnt < threshold]
            if under:
                print(f"    Underrepresented (<20% of mean): {', '.join(under)}")

    # Box size distribution
    if box_areas:
        areas = np.array(box_areas)
        print(f"\n  Box Size (normalized area):")
        print(f"    Mean: {areas.mean():.4f}, Median: {np.median(areas):.4f}")
        print(f"    Min: {areas.min():.4f}, Max: {areas.max():.4f}")
        print(f"    Std: {areas.std():.4f}")

        small = (areas < 0.001).sum()
        medium = ((areas >= 0.001) & (areas < 0.01)).sum()
        large = (areas >= 0.01).sum()
        print(f"    Small (<0.001): {small} ({small/len(areas)*100:.1f}%)")
        print(f"    Medium (0.001-0.01): {medium} ({medium/len(areas)*100:.1f}%)")
        print(f"    Large (>0.01): {large} ({large/len(areas)*100:.1f}%)")

        if small > len(areas) * 0.3:
            print(f"    WARNING: >30% small objects. Consider larger input resolution.")

    # Check image integrity
    print(f"\n  Checking image integrity (up to 100 samples)...")
    corrupted, checked = check_image_integrity(img_dir, max_check=100)
    if corrupted:
        print(f"    Corrupted images ({len(corrupted)}/{checked}):")
        for c in corrupted[:10]:
            print(f"      - {c}")
    else:
        print(f"    All {checked} checked images OK.")

    # Issues summary
    if issues:
        print(f"\n  Issues Found ({len(issues)}):")
        for issue in issues[:20]:
            print(f"    - {issue}")
        if len(issues) > 20:
            print(f"    ... and {len(issues) - 20} more")
    else:
        print(f"\n  No issues found.")

    return {
        'images': len(img_files),
        'labels': len(list(label_dir.glob('*.txt'))),
        'total_boxes': total_boxes,
        'empty_labels': empty_labels,
        'invalid_labels': invalid_labels,
        'class_counts': dict(class_counts),
        'box_areas': box_areas,
    }


def analyze_dataset(config_path):
    config = load_config(config_path)
    data_cfg = config.get('data', {})

    print("=" * 60)
    print("  Dataset Analysis Report")
    print(f"  Config: {config_path}")
    print(f"  Classes: {config.get('model', {}).get('num_classes', 'N/A')}")
    print("=" * 60)

    splits = {}
    for split in ['train', 'val', 'test']:
        key = f'{split}_path'
        path = data_cfg.get(key, '')
        if path:
            path = Path(path)
            if not path.is_absolute():
                path = PROJECT_ROOT / path
            if path.exists():
                splits[split] = str(path)
            else:
                print(f"\n  WARNING: {split} path not found: {path}")

    if not splits:
        print("\n  ERROR: No valid dataset splits found.")
        return

    results = {}
    for split_name, split_path in splits.items():
        results[split_name] = analyze_split(split_name, config, split_path)

    # Cross-split summary
    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    for split_name, result in results.items():
        if result:
            print(f"  {split_name}: {result['images']} images, {result['total_boxes']} boxes")

    # Check if classes are missing from training set
    if 'train' in results and results['train']:
        train_classes = set(results['train']['class_counts'].keys())
        all_classes = set(config.get('classes', []))
        missing = all_classes - train_classes
        if missing:
            print(f"\n  WARNING: {len(missing)} classes have NO training samples:")
            for cls in sorted(missing):
                print(f"    - {cls}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze and validate dataset')
    parser.add_argument('--config', type=str, default='configs/train_config.yaml')
    args = parser.parse_args()
    analyze_dataset(args.config)
