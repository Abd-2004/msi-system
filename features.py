import numpy as np
import cv2
from skimage.feature import hog, local_binary_pattern
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from typing import List, Tuple
from config import CONFIG
from utils import logger


def extract_features_single(image: np.ndarray) -> np.ndarray:
    img_resized = cv2.resize(image, CONFIG['image_size'])
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # Color Histogram
    color_feat = []
    for i in range(3):
        hist = cv2.calcHist([img_resized], [i], None,
                           [CONFIG['color_hist_bins']], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        color_feat.extend(hist)

    # HOG Features
    hog_feat = hog(
        gray,
        orientations=CONFIG['hog_orientations'],
        pixels_per_cell=CONFIG['hog_pixels_per_cell'],
        cells_per_block=CONFIG['hog_cells_per_block'],
        visualize=False,
        feature_vector=True
    )

    # LBP Features
    lbp = local_binary_pattern(gray, CONFIG['lbp_points'],
                               CONFIG['lbp_radius'], method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(),
                               bins=CONFIG['lbp_points'] + 2,
                               range=(0, CONFIG['lbp_points'] + 2))
    lbp_hist = lbp_hist.astype('float32')
    lbp_hist /= (lbp_hist.sum() + 1e-7)

    combined = np.concatenate([color_feat, hog_feat, lbp_hist])
    return combined


def extract_features(images: List, labels: List) -> Tuple[np.ndarray, np.ndarray]:
    logger.log("Extracting features...")

    X = []
    y = []

    with ThreadPoolExecutor(max_workers=CONFIG['n_jobs']) as executor:
        futures = {executor.submit(extract_features_single, img): lbl
                   for img, lbl in zip(images, labels)}

        for future in tqdm(as_completed(futures), total=len(futures), desc="Feature Extraction"):
            try:
                features = future.result()
                label = futures[future]
                X.append(features)
                y.append(label)
            except Exception as e:
                logger.log(f"Feature extraction failed for one image: {e}", "WARNING")

    return np.array(X), np.array(y)