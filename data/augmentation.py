import random
import numpy as np
import torch
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class DetectionAugmentor:

    def __init__(self, img_size=640, is_train=True):
        self.img_size = img_size
        self.is_train = is_train
        self.color_jitter = transforms.ColorJitter(
            brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1
        )
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __call__(self, image, bboxes, class_labels):
        img = image.copy()
        boxes = bboxes.copy()
        labels = class_labels.copy()

        if len(boxes) == 0:
            img = self._resize(img, self.img_size, self.img_size)
            img = self._to_normalized_tensor(img)
            return {'image': img, 'bboxes': np.zeros((0, 4), dtype=np.float32), 'class_labels': labels}

        h, w = img.shape[:2]

        if self.is_train:
            img, boxes, labels = self._random_resized_crop(img, boxes, labels, w, h)
            img, boxes = self._random_horizontal_flip(img, boxes)
            img, boxes = self._random_vertical_flip(img, boxes)
            img, boxes, labels = self._random_shift_scale_rotate(img, boxes, labels)
            img = self._apply_color_jitter(img)
            if random.random() < 0.3:
                img = self._apply_blur(img)
            img = self._apply_noise(img)
        else:
            img = self._resize(img, self.img_size, self.img_size)
            boxes = self._scale_boxes(boxes, w, h, self.img_size, self.img_size)

        boxes = self._clip_boxes(boxes, self.img_size, self.img_size)
        valid = self._filter_boxes(boxes, min_area=100)
        if len(valid) > 0:
            boxes = boxes[valid]
            labels = labels[valid]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            labels = np.array([], dtype=labels.dtype)

        img = self._to_normalized_tensor(img)

        return {'image': img, 'bboxes': boxes, 'class_labels': labels}

    def _resize(self, img, tw, th):
        import cv2
        return cv2.resize(img, (tw, th), interpolation=cv2.INTER_LINEAR)

    def _scale_boxes(self, boxes, ow, oh, tw, th):
        if len(boxes) == 0:
            return boxes
        boxes = boxes.copy()
        sx = tw / ow
        sy = th / oh
        boxes[:, [0, 2]] *= sx
        boxes[:, [1, 3]] *= sy
        return boxes

    def _random_resized_crop(self, img, boxes, w, h):
        scale = random.uniform(0.5, 1.0)
        ratio = random.uniform(0.75, 1.33)
        area = w * h
        target_area = scale * area

        cw = int(round((target_area * ratio) ** 0.5))
        ch = int(round((target_area / ratio) ** 0.5))

        cw = min(cw, w)
        ch = min(ch, h)

        if cw < 1:
            cw = 1
        if ch < 1:
            ch = 1

        x1 = random.randint(0, max(0, w - cw))
        y1 = random.randint(0, max(0, h - ch))

        x2 = x1 + cw
        y2 = y1 + ch

        img_crop = img[y1:y2, x1:x2]

        if len(boxes) > 0:
            orig_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            b = boxes.copy()
            b[:, [0, 2]] -= x1
            b[:, [1, 3]] -= y1
            b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, cw)
            b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, ch)

            crop_areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            visibility = crop_areas / np.maximum(orig_areas, 1e-6)
            keep = (crop_areas > 100) & (visibility > 0.3)
            boxes = b[keep]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)

        import cv2
        img_resized = cv2.resize(img_crop, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        if len(boxes) > 0:
            sx = self.img_size / cw
            sy = self.img_size / ch
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy

        return img_resized, boxes

    def _random_horizontal_flip(self, img, boxes):
        if random.random() < 0.5:
            import cv2
            img = cv2.flip(img, 1)
            if len(boxes) > 0:
                w = img.shape[1]
                boxes = boxes.copy()
                x1_old = boxes[:, 0].copy()
                boxes[:, 0] = w - boxes[:, 2]
                boxes[:, 2] = w - x1_old
        return img, boxes

    def _random_vertical_flip(self, img, boxes):
        if random.random() < 0.1:
            import cv2
            img = cv2.flip(img, 0)
            if len(boxes) > 0:
                h = img.shape[0]
                boxes = boxes.copy()
                y1_old = boxes[:, 1].copy()
                boxes[:, 1] = h - boxes[:, 3]
                boxes[:, 3] = h - y1_old
        return img, boxes

    def _random_shift_scale_rotate(self, img, boxes):
        if random.random() >= 0.5:
            return img, boxes

        import cv2
        h, w = img.shape[:2]
        shift_limit = 0.1
        scale_limit = 0.2
        rotate_limit = 15

        tx = random.uniform(-shift_limit, shift_limit) * w
        ty = random.uniform(-shift_limit, shift_limit) * h
        s = random.uniform(1 - scale_limit, 1 + scale_limit)
        angle = random.uniform(-rotate_limit, rotate_limit)

        cx, cy = w / 2, h / 2
        M = cv2.getRotationMatrix2D((cx, cy), angle, s)
        M[0, 2] += tx
        M[1, 2] += ty

        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        if len(boxes) > 0:
            b = boxes.copy()
            corners = np.array([
                [b[:, 0], b[:, 1]],
                [b[:, 2], b[:, 1]],
                [b[:, 2], b[:, 3]],
                [b[:, 0], b[:, 3]],
            ])  # shape (4, 2, N)
            # Separate x and y coordinates into two rows
            corners_flat = corners.transpose(1, 0, 2).reshape(2, -1)  # (2, 4*N)
            ones = np.ones((1, corners_flat.shape[1]))
            corners_h = np.vstack([corners_flat, ones])
            new_corners = M @ corners_h
            new_corners = new_corners.reshape(2, 4, -1)

            x_min = new_corners[0].min(axis=0)
            y_min = new_corners[1].min(axis=0)
            x_max = new_corners[0].max(axis=0)
            y_max = new_corners[1].max(axis=0)

            boxes = np.stack([x_min, y_min, x_max, y_max], axis=1)

            keep = (boxes[:, 2] - boxes[:, 0] > 2) & (boxes[:, 3] - boxes[:, 1] > 2)
            boxes = boxes[keep]

        return img, boxes

    def _apply_color_jitter(self, img):
        if random.random() < 0.5:
            from PIL import Image
            pil_img = Image.fromarray(img)
            pil_img = self.color_jitter(pil_img)
            img = np.array(pil_img)
        return img

    def _apply_blur(self, img):
        import cv2
        choice = random.random()
        ksize = random.choice([3, 5])
        if choice < 0.5:
            img = cv2.GaussianBlur(img, (ksize, ksize), 0)
        else:
            img = cv2.blur(img, (ksize, ksize))
        return img

    def _apply_noise(self, img):
        if random.random() < 0.2:
            noise = np.random.normal(0, random.uniform(5, 15), img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def _clip_boxes(self, boxes, w, h):
        if len(boxes) == 0:
            return boxes
        boxes = boxes.copy()
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
        return boxes

    def _filter_boxes(self, boxes, min_area=100, min_visibility=0.3):
        if len(boxes) == 0:
            return np.array([], dtype=np.int64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        valid = areas > min_area
        return np.where(valid)[0]

    def _filter_boxes_with_original(self, boxes, original_boxes, min_area=100, min_visibility=0.3):
        if len(boxes) == 0:
            return np.array([], dtype=np.int64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        orig_areas = (original_boxes[:, 2] - original_boxes[:, 0]) * (original_boxes[:, 3] - original_boxes[:, 1])
        visibility = areas / np.maximum(orig_areas, 1e-6)
        valid = (areas > min_area) & (visibility > min_visibility)
        return np.where(valid)[0]

    def _to_normalized_tensor(self, img):
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1)
        img = self.normalize(img)
        return img


def get_train_augmentation(img_size=640):
    return DetectionAugmentor(img_size=img_size, is_train=True)


def get_val_augmentation(img_size=640):
    return DetectionAugmentor(img_size=img_size, is_train=False)
