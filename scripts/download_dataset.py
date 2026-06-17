import os
import sys
import yaml
import shutil
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"

DATASET_PRESETS = {
    "vegetables": {
        "description": "蔬果综合检测模型",
        "workspace": "yolo-jpkho",
        "project": "combined-vegetables-fruits",
        "version": 1,
        "format": "yolov8",
        "data_dir": str(PROJECT_ROOT / "data" / "vegetables"),
        "config_path": str(CONFIGS_DIR / "dataset_vegetables.yaml"),
    },
    "fruits_veg": {
        "description": "果蔬标注检测模型",
        "workspace": "yolo-ynbsm",
        "project": "fruits-and-vegetables-annotation-kpaql",
        "version": 1,
        "format": "yolov8",
        "data_dir": str(PROJECT_ROOT / "data" / "fruits_veg"),
        "config_path": str(CONFIGS_DIR / "dataset_fruits_veg.yaml"),
    },
}


def download_with_roboflow_api(workspace, project, version, output_dir, api_key=None):
    try:
        from roboflow import Roboflow
    except ImportError:
        print("请先安装 roboflow: pip install roboflow")
        sys.exit(1)

    if api_key is None:
        api_key = os.environ.get('ROBOFLOW_API_KEY', '')
        if not api_key:
            print("=" * 60)
            print("Roboflow API Key 未设置!")
            print()
            print("获取方式:")
            print("  1. 访问 https://app.roboflow.com/settings/api")
            print("  2. 复制你的 Private API Key")
            print()
            print("设置方式 (任选其一):")
            print("  方式一: 环境变量")
            print("    set ROBOFLOW_API_KEY=你的API_KEY")
            print()
            print("  方式二: 命令行参数")
            print("    python scripts/download_dataset.py --api-key 你的API_KEY")
            print("=" * 60)
            sys.exit(1)

    print(f"正在下载数据集: {workspace}/{project} v{version}")
    rf = Roboflow(api_key=api_key)
    p = rf.workspace(workspace).project(project)
    dataset = p.version(version).download("yolov8", location=str(output_dir))
    print(f"数据集已下载到: {output_dir}")
    return output_dir


def download_manual_instructions(preset_name, output_dir):
    preset = DATASET_PRESETS.get(preset_name)
    if not preset:
        print(f"未知预设: {preset_name}")
        return

    print("=" * 60)
    print(f"手动下载数据集: {preset['description']}")
    print("=" * 60)
    print()
    print(f"1. 访问 Roboflow Universe:")
    print(f"   https://universe.roboflow.com/{preset['workspace']}/{preset['project']}")
    print()
    print("2. 点击 'Download' 按钮")
    print("3. 选择格式: YOLOv8")
    print("4. 选择 'Show download code'")
    print("5. 复制下载代码到 Jupyter Notebook 运行")
    print()
    print(f"6. 下载完成后，将数据集移动到: {output_dir}")
    print()
    print("或直接使用 Roboflow API 自动下载:")
    print(f"   python scripts/download_dataset.py --preset {preset_name} --api-key YOUR_KEY")
    print("=" * 60)


def normalize_roboflow_structure(dataset_dir, output_dir):
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)

    possible_layouts = [
        {"train": "train", "val": "valid", "test": "test"},
        {"train": "train", "val": "val", "test": "test"},
        {"train": "train", "val": "valid"},
        {"train": "train", "val": "val"},
    ]

    source_layout = None
    for layout in possible_layouts:
        train_dir = dataset_dir / layout["train"]
        if train_dir.exists() and (train_dir / "images").exists():
            source_layout = layout
            break

    if source_layout is None:
        if (dataset_dir / "images").exists():
            source_layout = {"train": "."}
        else:
            print(f"错误: 无法识别数据集目录结构: {dataset_dir}")
            print(f"目录内容: {list(dataset_dir.iterdir())}")
            return None

    for split_name in ["train", "val", "test"]:
        src_split = source_layout.get(split_name)
        if src_split is None:
            continue
        src_dir = dataset_dir / src_split
        if not src_dir.exists():
            continue

        dst_img_dir = output_dir / split_name / "images"
        dst_lbl_dir = output_dir / split_name / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        if (src_dir / "images").exists():
            for f in (src_dir / "images").iterdir():
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                    shutil.copy2(f, dst_img_dir / f.name)
        elif src_dir.parent == dataset_dir:
            for f in src_dir.iterdir():
                if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
                    shutil.copy2(f, dst_img_dir / f.name)

        if (src_dir / "labels").exists():
            for f in (src_dir / "labels").iterdir():
                if f.suffix.lower() == '.txt':
                    shutil.copy2(f, dst_lbl_dir / f.name)

    data_yaml_path = None
    for candidate in [dataset_dir / "data.yaml", dataset_dir / "data.yml"]:
        if candidate.exists():
            data_yaml_path = candidate
            break

    if data_yaml_path:
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            original_config = yaml.safe_load(f)

        class_names = original_config.get('names', [])
        if isinstance(class_names, dict):
            class_names = [class_names[k] for k in sorted(class_names.keys(), key=int)]
        nc = original_config.get('nc', len(class_names))
    else:
        label_files = list((output_dir / "train" / "labels").glob("*.txt"))
        max_cls = -1
        for lf in label_files:
            with open(lf, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        max_cls = max(max_cls, int(float(parts[0])))
        nc = max_cls + 1
        class_names = [f"class_{i}" for i in range(nc)]

    new_config = {
        'path': str(output_dir.resolve()),
        'train': str((output_dir / "train" / "images").resolve()),
        'val': str((output_dir / "val" / "images").resolve()),
        'test': str((output_dir / "test" / "images").resolve()),
        'nc': nc,
        'names': class_names,
    }

    config_path = output_dir / "data.yaml"
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(new_config, f, default_flow_style=False, allow_unicode=True)

    return config_path


def verify_dataset(dataset_dir):
    dataset_dir = Path(dataset_dir)
    config_path = dataset_dir / "data.yaml"

    if not config_path.exists():
        print(f"错误: 未找到 data.yaml")
        return False

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    nc = config.get('nc', 0)
    names = config.get('names', [])

    print("=" * 60)
    print("数据集验证报告")
    print("=" * 60)
    print(f"类别数: {nc}")
    print(f"类别名: {names}")

    total_images = 0
    total_labels = 0
    total_objects = 0
    class_counts = {}

    for split in ['train', 'val', 'test']:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"

        if not img_dir.exists():
            print(f"\n{split}: 目录不存在")
            continue

        images = list(img_dir.glob("*"))
        images = [f for f in images if f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')]
        labels = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        matched = 0
        split_objects = 0
        for img in images:
            lbl = lbl_dir / (img.stem + '.txt')
            if lbl.exists():
                matched += 1
                with open(lbl, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cls_id = int(parts[0])
                            class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                            split_objects += 1

        total_images += len(images)
        total_labels += len(labels)
        total_objects += split_objects

        print(f"\n{split}:")
        print(f"  图片数: {len(images)}")
        print(f"  标签数: {len(labels)}")
        print(f"  匹配数: {matched}")
        print(f"  目标数: {split_objects}")

    print(f"\n总计:")
    print(f"  图片: {total_images}")
    print(f"  标注: {total_objects}")

    print(f"\n各类别样本数:")
    for cls_id in sorted(class_counts.keys()):
        name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
        count = class_counts[cls_id]
        bar = "█" * min(count // 10, 50)
        print(f"  {name:<20s} {count:>6d} {bar}")

    print("=" * 60)
    return True


def generate_dataset_config(dataset_dir, config_path):
    dataset_dir = Path(dataset_dir)
    config_path = Path(config_path)

    with open(dataset_dir / 'data.yaml', 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)

    nc = data_config.get('nc')
    names = data_config.get('names')
    if nc is None or names is None:
        print("Error: data.yaml missing 'nc' or 'names' keys")
        return

    ds_config = {
        'path': str(dataset_dir.resolve()),
        'train': 'train/images',
        'val': 'val/images',
        'nc': nc,
        'names': names,
    }

    if (dataset_dir / 'test').exists():
        ds_config['test'] = 'test/images'

    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(ds_config, f, default_flow_style=False, allow_unicode=True)

    print(f"数据集配置已保存: {config_path}")
    return config_path


def generate_updated_config(dataset_dir, template_config_path, output_config_path):
    dataset_dir = Path(dataset_dir)
    with open(dataset_dir / 'data.yaml', 'r', encoding='utf-8') as f:
        data_config = yaml.safe_load(f)

    with open(template_config_path, 'r', encoding='utf-8') as f:
        train_config = yaml.safe_load(f)

    rel = str(dataset_dir.relative_to(PROJECT_ROOT)).replace('\\', '/')
    train_config['data']['train_path'] = f'{rel}/train'
    train_config['data']['val_path'] = f'{rel}/val'
    train_config['data']['test_path'] = f'{rel}/test'
    train_config['data']['dataset_yaml'] = f'{rel}/data.yaml'
    train_config['model']['num_classes'] = data_config['nc']
    train_config['classes'] = data_config['names']

    with open(output_config_path, 'w', encoding='utf-8') as f:
        yaml.dump(train_config, f, default_flow_style=False, allow_unicode=True)

    print(f"训练配置已更新: {output_config_path}")
    return output_config_path


def main():
    parser = argparse.ArgumentParser(description='下载 Roboflow 开源蔬果数据集')
    parser.add_argument('--preset', type=str, default='vegetables',
                        choices=list(DATASET_PRESETS.keys()),
                        help='预设数据集名称')
    parser.add_argument('--api-key', type=str, default=None,
                        help='Roboflow API Key')
    parser.add_argument('--output', type=str, default=None,
                        help='输出目录 (默认使用预设中的 data_dir)')
    parser.add_argument('--custom', type=str, default=None,
                        help='自定义数据集路径 (已下载的 Roboflow YOLO 格式数据集)')
    parser.add_argument('--verify-only', action='store_true',
                        help='仅验证已有数据集')
    parser.add_argument('--list-presets', action='store_true',
                        help='列出所有可用预设数据集')
    args = parser.parse_args()

    if args.list_presets:
        print("\n可用预设数据集:")
        print("-" * 60)
        for name, info in DATASET_PRESETS.items():
            print(f"  {name:<20s} {info['description']}")
            print(f"  {'':20s} Roboflow: {info['workspace']}/{info['project']} v{info['version']}")
            print(f"  {'':20s} 数据目录: {info['data_dir']}")
        print()
        print("使用方式:")
        print("  python scripts/download_dataset.py --preset vegetables --api-key YOUR_KEY")
        print("  python scripts/download_dataset.py --preset fruits_veg --api-key YOUR_KEY")
        return

    preset = DATASET_PRESETS[args.preset]
    output_dir = Path(args.output) if args.output else Path(preset['data_dir'])
    dataset_config_path = preset['config_path']

    if args.verify_only:
        verify_dataset(output_dir)
        return

    if args.custom:
        custom_path = Path(args.custom)
        if not custom_path.exists():
            print(f"错误: 路径不存在: {custom_path}")
            return
        print(f"处理自定义数据集: {custom_path}")
        config_path = normalize_roboflow_structure(custom_path, output_dir)
        if config_path:
            verify_dataset(output_dir)
            generate_dataset_config(output_dir, dataset_config_path)
            generate_updated_config(output_dir, 'configs/train_config.yaml', 'configs/train_config.yaml')
        return

    temp_dir = output_dir.parent / '_raw_download'

    try:
        download_with_roboflow_api(
            workspace=preset['workspace'],
            project=preset['project'],
            version=preset['version'],
            output_dir=temp_dir,
            api_key=args.api_key,
        )

        config_path = normalize_roboflow_structure(temp_dir, output_dir)
        if config_path:
            verify_dataset(output_dir)
            generate_dataset_config(output_dir, dataset_config_path)
            generate_updated_config(output_dir, 'configs/train_config.yaml', 'configs/train_config.yaml')

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
