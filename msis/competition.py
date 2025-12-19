"""
Material Classification - Standalone Image Classifier
Classify any image using trained model

Requirements:
    pip install opencv-python numpy scikit-learn scikit-image matplotlib

Usage:
    python classify_image.py path/to/image.jpg
    python classify_image.py image1.jpg image2.png image3.jpg  # Multiple images
"""

import cv2
import numpy as np
import pickle
import sys
import argparse
from pathlib import Path
from typing import Tuple
from skimage.feature import hog, local_binary_pattern
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'image_size': (128, 128),
    'color_hist_bins': 16,
    'hog_orientations': 9,
    'hog_pixels_per_cell': (8, 8),
    'hog_cells_per_block': (2, 2),
    'lbp_points': 24,
    'lbp_radius': 3,
    'confidence_threshold': 0.6
}

class_names = {
    0: 'Glass',
    1: 'Paper',
    2: 'Cardboard',
    3: 'Plastic',
    4: 'Metal',
    5: 'Trash',
    6: 'Unknown'
}

# ============================================================================
# SIMPLE LOGGER
# ============================================================================

class Logger:
    def log(self, message: str, level: str = "INFO"):
        print(f"[{level}] {message}")

logger = Logger()

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_features_single(image: np.ndarray) -> np.ndarray:
    """Extract combined features from a single image"""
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
    
    return np.concatenate([color_feat, hog_feat, lbp_hist])

# ============================================================================
# DEMOCLASSIFIER
# ============================================================================

class DemoClassifier:
    """classifier"""

    def __init__(self, model, scaler, pca, use_pca, config):
        self.model = model
        self.scaler = scaler
        self.pca = pca
        self.use_pca = use_pca
        self.config = config
        logger.log("classifier initialized")

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for classification"""
        if frame is None or frame.size == 0:
            raise ValueError("Invalid frame")
        return frame

    def classify(self, frame: np.ndarray) -> Tuple[int, float, str]:
        """
        Classify a single frame
        Returns: (class_id, confidence, class_name)
        """
        try:
            # Extract features
            features = extract_features_single(frame)
            features_scaled = self.scaler.transform([features])

            if self.use_pca:
                features_scaled = self.pca.transform(features_scaled)

            # Predict with probability
            proba = self.model.predict_proba(features_scaled)[0]
            confidence = np.max(proba)
            pred = np.argmax(proba)

            # Apply rejection threshold
            if confidence < self.config['confidence_threshold']:
                pred = 6
                class_name = "Unknown"
            else:
                class_name = class_names[pred]

            return pred, confidence, class_name

        except Exception as e:
            logger.log(f"Classification error: {e}", "ERROR")
            return 6, 0.0, "Error"

    def annotate_frame(self, frame: np.ndarray, pred: int,
                      confidence: float, class_name: str) -> np.ndarray:
        """Add classification result overlay to frame"""
        annotated = frame.copy()

        # Background rectangle
        cv2.rectangle(annotated, (10, 10), (400, 100), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (400, 100), (255, 255, 255), 2)

        # Class name
        color = (0, 255, 0) if confidence >= self.config['confidence_threshold'] else (0, 165, 255)
        cv2.putText(annotated, f"Class: {class_name}", (20, 45),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)

        # Confidence
        cv2.putText(annotated, f"Confidence: {confidence:.2%}", (20, 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        return annotated

# ============================================================================
# MODEL LOADER
# ============================================================================

def load_model(model_path: str = 'best_model_complete.pkl'):
    """Load trained model"""
    logger.log(f"Loading model from {model_path}...")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    with open(model_path, 'rb') as f:
        artifacts = pickle.load(f)
    
    model = artifacts['best_model']
    scaler = artifacts['scaler']
    pca = artifacts.get('pca', None)
    use_pca = artifacts.get('use_pca', False)
    config = artifacts.get('config', CONFIG)
    
    logger.log(f"Model loaded: {artifacts['best_model_name']}")
    
    return model, scaler, pca, use_pca, config

# ============================================================================
# IMAGE CLASSIFICATION
# ============================================================================

def classify_image(image_path: str, classifier: DemoClassifier, 
                  save_result: bool = True, show_result: bool = False):
    """Classify a single image"""
    
    # Check if file exists
    if not Path(image_path).exists():
        logger.log(f"Image not found: {image_path}", "ERROR")
        return None
    
    logger.log(f"Processing: {image_path}")
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        logger.log(f"Failed to load image: {image_path}", "ERROR")
        return None
    
    logger.log(f"Image size: {img.shape}")
    
    # Classify
    pred, conf, cls_name = classifier.classify(img)
    
    # Print results
    print("\n" + "="*70)
    print("CLASSIFICATION RESULTS")
    print("="*70)
    print(f"  📦 Material Class: {cls_name}")
    print(f"  🎯 Confidence: {conf:.2%}")
    print(f"  🔢 Class ID: {pred}")
    
    if conf < CONFIG['confidence_threshold']:
        print(f"  ⚠️  Status: LOW CONFIDENCE - Classified as Unknown")
    elif conf >= 0.8:
        print(f"  ✅ Status: HIGH CONFIDENCE")
    else:
        print(f"  ⚡ Status: MODERATE CONFIDENCE")
    print("="*70 + "\n")
    
    # Annotate
    annotated = classifier.annotate_frame(img, pred, conf, cls_name)
    
    # Save result
    if save_result:
        output_path = Path(image_path).stem + "_classified" + Path(image_path).suffix
        cv2.imwrite(output_path, annotated)
        logger.log(f"Saved: {output_path}", "SUCCESS")
    
    # Show result
    if show_result:
        plt.figure(figsize=(12, 8))
        plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        plt.title(f"{cls_name} ({conf:.2%})", fontsize=16, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.show()
    
    return {
        'filename': image_path,
        'class': cls_name,
        'confidence': conf,
        'class_id': pred
    }

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Classify material images using trained model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python classify_image.py bottle.jpg
  python classify_image.py image1.jpg image2.png --show
  python classify_image.py *.jpg --no-save
  python classify_image.py test.jpg --model my_model.pkl
        '''
    )
    
    parser.add_argument('images', nargs='+', help='Image file(s) to classify')
    parser.add_argument('--model', default='best_model_complete.pkl',
                       help='Path to model file (default: best_model_complete.pkl)')
    parser.add_argument('--show', action='store_true',
                       help='Display results with matplotlib')
    parser.add_argument('--no-save', action='store_true',
                       help='Do not save annotated images')
    
    args = parser.parse_args()
    
    print("="*70)
    print("MATERIAL CLASSIFICATION SYSTEM")
    print("="*70)
    print()
    
    try:
        # Load model
        model, scaler, pca, use_pca, config = load_model(args.model)
        
        # Initialize classifier
        classifier = DemoClassifier(model, scaler, pca, use_pca, config)
        
        # Process images
        results = []
        for image_path in args.images:
            result = classify_image(
                image_path, 
                classifier,
                save_result=not args.no_save,
                show_result=args.show
            )
            if result:
                results.append(result)
        
        # Summary
        if len(results) > 1:
            print("\n" + "="*70)
            print("BATCH SUMMARY")
            print("="*70)
            for r in results:
                print(f"{Path(r['filename']).name:30s} → {r['class']:12s} ({r['confidence']:.2%})")
            print(f"\nTotal: {len(results)} images classified")
        
        logger.log("Classification complete!", "SUCCESS")
    
    except FileNotFoundError as e:
        logger.log(str(e), "ERROR")
        print("\n💡 Make sure 'best_model_complete.pkl' is in the same directory")
        sys.exit(1)
    
    except Exception as e:
        logger.log(f"Error: {e}", "ERROR")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
