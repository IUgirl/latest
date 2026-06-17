import os
import sys
import time
import cv2
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from models import YOLOv11FoodDetection


@dataclass
class DetectionResult:
    class_name: str
    confidence: float
    bbox: List[float]
    class_id: int


@dataclass
class DetectionResponse:
    detections: List[DetectionResult]
    count_by_class: Dict[str, int]
    total_count: int
    inference_time_ms: float
    image_width: int
    image_height: int


class FoodDetector:

    def __init__(
        self,
        weights_path: str = 'weights/best_model.pth',
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
    ):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))

        self.class_names = None

        self._load_model(weights_path)

    def _load_model(self, weights_path: str):
        if not os.path.exists(weights_path):
            print(f"Warning: Weights file not found at {weights_path}. Using random weights.")
            from data.food_dataset import FOOD_CLASSES
            self.class_names = FOOD_CLASSES
            self.model = YOLOv11FoodDetection(
                num_classes=len(self.class_names),
                backbone_type='efficientnet_b2',
                backbone_pretrained=False,
                use_cbam=True,
                use_swin=True,
            ).to(self.device)
        else:
            checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
            config = checkpoint.get('config', {})
            model_cfg = config.get('model', {})
            classes = config.get('classes', None)

            if classes is not None:
                self.class_names = classes
            else:
                from data.food_dataset import FOOD_CLASSES
                self.class_names = FOOD_CLASSES

            self.model = YOLOv11FoodDetection(
                num_classes=model_cfg.get('num_classes', len(self.class_names)),
                backbone_type=model_cfg.get('backbone_type', 'efficientnet_b2'),
                backbone_pretrained=False,
                use_cbam=model_cfg.get('use_cbam', True),
                use_swin=model_cfg.get('use_swin', True),
            ).to(self.device)

            self.model.load_state_dict(checkpoint['model_state_dict'])

        self.model.eval()
        self.img_size = 640

    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img = cv2.resize(image, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        return img_tensor.to(self.device)

    def _postprocess(self, detections_raw: list, orig_w: int, orig_h: int) -> List[DetectionResult]:
        detections = []
        if not detections_raw or not detections_raw[0]:
            return detections

        det = detections_raw[0]
        if det['scores'].numel() == 0:
            return detections

        scores = det['scores'].cpu().numpy()
        class_ids = det['class_ids'].cpu().numpy().astype(int)
        boxes = det['boxes'].cpu().numpy()

        scale_x = orig_w / self.img_size
        scale_y = orig_h / self.img_size

        for i in range(len(scores)):
            cx, cy, bw, bh = boxes[i]
            cx *= scale_x
            cy *= scale_y
            bw *= scale_x
            bh *= scale_y

            x1 = float(max(0, cx - bw / 2))
            y1 = float(max(0, cy - bh / 2))
            x2 = float(min(orig_w, cx + bw / 2))
            y2 = float(min(orig_h, cy + bh / 2))

            cls_id = int(class_ids[i])
            detections.append(DetectionResult(
                class_name=self.class_names[cls_id] if 0 <= cls_id < len(self.class_names) else f'class_{cls_id}',
                confidence=float(scores[i]),
                bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                class_id=cls_id,
            ))

        return detections

    def detect_image(self, image: np.ndarray) -> DetectionResponse:
        h, w = image.shape[:2]
        start_time = time.time()

        input_tensor = self._preprocess(image)
        detections_raw = self.model.detect(input_tensor, self.conf_threshold, self.iou_threshold)
        detections = self._postprocess(detections_raw, w, h)
        inference_time = (time.time() - start_time) * 1000

        count_by_class = Counter(d.class_name for d in detections)

        return DetectionResponse(
            detections=detections,
            count_by_class=dict(count_by_class),
            total_count=len(detections),
            inference_time_ms=round(inference_time, 2),
            image_width=w,
            image_height=h,
        )

    def detect_frame(self, frame: np.ndarray) -> tuple:
        h, w = frame.shape[:2]
        start_time = time.time()

        input_tensor = self._preprocess(frame)
        detections_raw = self.model.detect(input_tensor, self.conf_threshold, self.iou_threshold)
        detections = self._postprocess(detections_raw, w, h)
        inference_time = (time.time() - start_time) * 1000

        annotated = frame.copy()
        colors = [
            (255, 56, 56), (255, 157, 151), (255, 112, 31),
            (255, 178, 29), (207, 210, 49), (72, 249, 10),
            (146, 204, 23), (61, 219, 134), (26, 147, 52),
            (0, 212, 187), (44, 153, 168), (0, 165, 255),
            (58, 104, 255), (88, 51, 204), (137, 62, 189),
            (183, 65, 152), (239, 80, 126), (255, 99, 99),
            (255, 136, 0), (180, 210, 120),
        ]

        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            color = colors[det.class_id % len(colors)]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"{det.class_name} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 10), (x1 + tw + 5, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        count_by_class = Counter(d.class_name for d in detections)
        info_text = f"Objects: {len(detections)} | Time: {inference_time:.1f}ms"
        cv2.putText(annotated, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        count_y = 60
        for cls_name, count in count_by_class.items():
            cv2.putText(annotated, f"{cls_name}: {count}", (10, count_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            count_y += 25

        return annotated, detections, inference_time
