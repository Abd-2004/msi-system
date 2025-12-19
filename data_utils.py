import os
import random
import shutil
from pathlib import Path
from collections import Counter
from typing import List, Tuple
import cv2
from tqdm import tqdm

from utils import logger, validate_image, safe_extract_zip
from config import training_classes, CONFIG


def prepare_dataset_from_zip(zip_path: str, extract_to: str = 'dataset') -> str:
    dst = Path(extract_to)
    if dst.exists() and dst.is_dir():
        shutil.rmtree(dst)
        logger.log(f"{dst} existed and was removed.")
    dst.mkdir(parents=True, exist_ok=True)
    safe_extract_zip(zip_path, extract_to)
    return str(dst)


def load_dataset_robust(base_path: str) -> Tuple[List, List]:
    images = []
    labels = []
    skipped = 0

    logger.log("Scanning for image folders...")

    for root, dirs, files in os.walk(base_path):
        for class_id, class_name in training_classes.items():
            possible_names = [
                class_name.lower(),
                class_name,
                str(class_id),
                f'class_{class_id}',
                class_name.replace(' ', '_').lower()
            ]

            for possible_name in possible_names:
                class_path = os.path.join(root, possible_name)
                if os.path.exists(class_path):
                    logger.log(f"Found {class_name} at {class_path}")

                    img_files = [f for f in os.listdir(class_path)
                                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

                    for img_file in tqdm(img_files, desc=f"Loading {class_name}", leave=False):
                        img_path = os.path.join(class_path, img_file)

                        if not validate_image(img_path):
                            skipped += 1
                            continue

                        img = cv2.imread(img_path)
                        if img is not None and img.size > 0:
                            images.append(img)
                            labels.append(class_id)
                    break

    if skipped > 0:
        logger.log(f"Skipped {skipped} corrupt/invalid images", "WARNING")

    return images, labels


def augment_image_random(image):
    import numpy as np
    technique = random.choice(['flip', 'rotate', 'brightness', 'scale', 'blur'])

    if technique == 'flip':
        return cv2.flip(image, 1)

    elif technique == 'rotate':
        angle = random.choice([-15, -10, 10, 15])
        h, w = image.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    elif technique == 'brightness':
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        adjustment = random.randint(-30, 30)
        hsv[:, :, 2] = cv2.add(hsv[:, :, 2], adjustment)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    elif technique == 'scale':
        scale = random.uniform(1.05, 1.15)
        h, w = image.shape[:2]
        scaled = cv2.resize(image, None, fx=scale, fy=scale)
        h_new, w_new = scaled.shape[:2]
        start_h = (h_new - h) // 2
        start_w = (w_new - w) // 2
        return scaled[start_h:start_h + h, start_w:start_w + w]

    elif technique == 'blur':
        kernel_size = random.choice([3, 5])
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    return image


def balance_augment(images: List, labels: List, target: int = None):
    """Augment images to reach `target` samples per class."""
    from collections import Counter
    if target is None:
        target = CONFIG['target_samples_per_class']

    augmented_images = []
    augmented_labels = []

    class_counts = Counter(labels)

    for class_id in training_classes.keys():
        class_imgs = [img for img, lbl in zip(images, labels) if lbl == class_id]
        current_count = len(class_imgs)
        needed = max(0, target - current_count)

        logger.log(f"Class {class_id} ({training_classes[class_id]}): {current_count} -> {target} samples")

        augmented_images.extend(class_imgs)
        augmented_labels.extend([class_id] * len(class_imgs))

        while needed > 0 and len(class_imgs) > 0:
            img = random.choice(class_imgs)
            aug_img = augment_image_random(img)
            augmented_images.append(aug_img)
            augmented_labels.append(class_id)
            needed -= 1

    return augmented_images, augmented_labels