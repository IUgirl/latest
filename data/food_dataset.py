import os
import logging
import cv2
import yaml
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path

logger = logging.getLogger(__name__)


FOOD_CLASSES = [
    'rice', 'noodles', 'bread', 'chicken', 'pork', 'beef', 'fish',
    'egg', 'tofu', 'tomato', 'potato', 'carrot', 'cabbage', 'broccoli',
    'apple', 'banana', 'orange', 'milk', 'juice', 'soup',
]


class FoodDataset(Dataset):

    def __init__(self, img_dir, label_dir, class_names=None, transform=None, img_size=640):
        self.img_dir = Path(img_dir)
        self.label_dir = Path(label_dir)
        self.class_names = class_names or FOOD_CLASSES
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.transform = transform
        self.img_size = img_size
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        self.img_files = sorted([
            f for f in self.img_dir.iterdir()
            if f.suffix.lower() in img_exts and not f.name.startswith('.')
        ])

        self.label_files = []
        for img_file in self.img_files:
            label_file = self.label_dir / (img_file.stem + '.txt')
            self.label_files.append(label_file if label_file.exists() else None)

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to read image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w = img.shape[:2]
        boxes = []
        class_labels = []

        label_file = self.label_files[idx]
        if label_file is not None and label_file.exists():
            with open(label_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 5:
                        cls_id = int(float(parts[0]))
                        if cls_id < 0 or cls_id >= len(self.class_names):
                            continue
                        cx = float(parts[1]) * w
                        cy = float(parts[2]) * h
                        bw = float(parts[3]) * w
                        bh = float(parts[4]) * h

                        if bw < 1 or bh < 1:
                            continue

                        x1 = cx - bw / 2
                        y1 = cy - bh / 2
                        x2 = cx + bw / 2
                        y2 = cy + bh / 2

                        x1 = max(0, x1)
                        y1 = max(0, y1)
                        x2 = min(w, x2)
                        y2 = min(h, y2)

                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])
                            class_labels.append(cls_id)

        boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        class_labels = np.array(class_labels, dtype=np.int64) if class_labels else np.array([], dtype=np.int64)

        if self.transform is not None:
            try:
                result = self.transform(image=img, bboxes=boxes, class_labels=class_labels)
                img_tensor = result['image']
                boxes_out = result['bboxes']
                labels_out = result['class_labels']
                if len(boxes_out) > 0:
                    boxes = np.array(boxes_out, dtype=np.float32)
                    class_labels = np.array(labels_out, dtype=np.int64)
                else:
                    boxes = np.zeros((0, 4), dtype=np.float32)
                    class_labels = np.array([], dtype=np.int64)
            except Exception as e:
                logger.warning(f"Transform failed for sample {img_path}, using fallback: {e}")
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
                img_tensor = self.normalize(img_tensor)
        else:
            img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            img_tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)
            img_tensor = self.normalize(img_tensor)
            if len(boxes) > 0:
                sx = self.img_size / w
                sy = self.img_size / h
                boxes[:, [0, 2]] *= sx
                boxes[:, [1, 3]] *= sy

        if len(boxes) > 0:
            target = np.zeros((len(boxes), 6), dtype=np.float32)
            target[:, 0] = 0
            target[:, 1] = class_labels
            target[:, 2:6] = boxes
            target = torch.from_numpy(target)
        else:
            target = torch.zeros((0, 6), dtype=torch.float32)

        return img_tensor, target

    @staticmethod
    def collate_fn(batch):
        imgs, targets = zip(*batch)
        imgs = torch.stack(imgs, 0)
        new_targets = []
        for i, t in enumerate(targets):
            if t.shape[0] > 0:
                t[:, 0] = i
                new_targets.append(t)
        if new_targets:
            targets = torch.cat(new_targets, 0)
        else:
            targets = torch.zeros((0, 6), dtype=torch.float32)
        return imgs, targets

    @classmethod
    def from_yaml(cls, data_yaml_path, split='train', transform=None, img_size=640):
        data_yaml_path = Path(data_yaml_path)
        with open(data_yaml_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        class_names = config.get('names', FOOD_CLASSES)
        if isinstance(class_names, dict):
            class_names = [class_names[k] for k in sorted(class_names.keys(), key=int)]

        dataset_root = data_yaml_path.parent

        split_path = config.get(split, '')
        if split_path and Path(split_path).exists():
            img_dir = Path(split_path)
        else:
            img_dir = dataset_root / split / 'images'

        if not img_dir.exists():
            alt = dataset_root / split
            if (alt / 'images').exists():
                img_dir = alt / 'images'
            elif alt.exists():
                has_imgs = any(
                    f.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
                    for f in alt.iterdir() if f.is_file()
                )
                if has_imgs:
                    img_dir = alt

        label_dir = img_dir.parent / 'labels'
        if not label_dir.exists():
            label_dir = dataset_root / split / 'labels'

        if not img_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {img_dir}")
        if not label_dir.exists():
            raise FileNotFoundError(f"Label directory not found: {label_dir}")

        return cls(
            img_dir=str(img_dir),
            label_dir=str(label_dir),
            class_names=class_names,
            transform=transform,
            img_size=img_size,
        )
