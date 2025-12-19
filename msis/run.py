"""
Material Stream Identification System - Real-Time Camera Application
Run this on your local machine with trained models

Requirements:
    pip install opencv-python numpy scikit-learn scikit-image

Usage:
    python realtime_camera.py

Controls:
    - Press 'q' to quit
    - Press 's' to save current frame
    - Press 'p' to pause/unpause
"""

import cv2
import numpy as np
import pickle
import time
from pathlib import Path
from typing import Tuple, Optional
from skimage.feature import hog, local_binary_pattern

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration settings"""
    # Model files (ensure these exist in same directory)
    MODEL_FILE = 'best_model_complete.pkl'  # or 'best_model_complete_improved.pkl'
    
    # Camera settings
    CAMERA_INDEX = 1  # 0 for default camera, 1 for external
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FPS_DISPLAY = True
    
    # Display settings
    WINDOW_NAME = 'Material Classification System'
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.8
    FONT_THICKNESS = 2
    
    # Colors (BGR format)
    COLOR_HIGH_CONF = (0, 255, 0)      # Green
    COLOR_LOW_CONF = (0, 165, 255)     # Orange
    COLOR_UNKNOWN = (0, 0, 255)        # Red
    COLOR_TEXT_BG = (0, 0, 0)          # Black
    COLOR_TEXT = (255, 255, 255)       # White
    
    # Feature extraction settings
    IMAGE_SIZE = (128, 128)
    COLOR_HIST_BINS = 16
    HOG_ORIENTATIONS = 9
    HOG_PIXELS_PER_CELL = (8, 8)
    HOG_CELLS_PER_BLOCK = (2, 2)
    LBP_POINTS = 24
    LBP_RADIUS = 3

CONFIG = Config()

# ============================================================================
# CLASS NAMES
# ============================================================================

CLASS_NAMES = {
    0: 'Glass',
    1: 'Paper',
    2: 'Cardboard',
    3: 'Plastic',
    4: 'Metal',
    5: 'Trash',
    6: 'Unknown'
}

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def extract_features_single(image: np.ndarray) -> np.ndarray:
    """Extract combined features from a single image"""
    # Resize
    img_resized = cv2.resize(image, CONFIG.IMAGE_SIZE)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    # 1. Color Histogram
    color_feat = []
    for i in range(3):
        hist = cv2.calcHist([img_resized], [i], None, 
                           [CONFIG.COLOR_HIST_BINS], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        color_feat.extend(hist)
    
    # 2. HOG Features
    hog_feat = hog(
        gray,
        orientations=CONFIG.HOG_ORIENTATIONS,
        pixels_per_cell=CONFIG.HOG_PIXELS_PER_CELL,
        cells_per_block=CONFIG.HOG_CELLS_PER_BLOCK,
        visualize=False,
        feature_vector=True
    )
    
    # 3. LBP Features
    lbp = local_binary_pattern(gray, CONFIG.LBP_POINTS, 
                               CONFIG.LBP_RADIUS, method='uniform')
    lbp_hist, _ = np.histogram(lbp.ravel(), 
                               bins=CONFIG.LBP_POINTS + 2,
                               range=(0, CONFIG.LBP_POINTS + 2))
    lbp_hist = lbp_hist.astype('float32')
    lbp_hist /= (lbp_hist.sum() + 1e-7)
    
    # Combine all features
    combined = np.concatenate([color_feat, hog_feat, lbp_hist])
    return combined

# ============================================================================
# MODEL LOADER
# ============================================================================

class ModelLoader:
    """Load trained models and transformers"""
    
    def __init__(self, model_path: str):
        """Load all model artifacts"""
        print(f"Loading model from {model_path}...")
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        with open(model_path, 'rb') as f:
            artifacts = pickle.load(f)
        
        self.model = artifacts['best_model']
        self.scaler = artifacts['scaler']
        self.transformer = artifacts.get('transformer', None)
        self.transformer_type = artifacts.get('transformer_type', 'none')
        self.config = artifacts.get('config', {})
        self.confidence_threshold = self.config.get('confidence_threshold', 0.6)
        
        print(f"✓ Model loaded: {artifacts['best_model_name']}")
        print(f"  Transformer: {self.transformer_type}")
        print(f"  Confidence threshold: {self.confidence_threshold}")

# ============================================================================
# REAL-TIME CLASSIFIER
# ============================================================================

class RealtimeClassifier:
    """Real-time classification with webcam"""
    
    def __init__(self, model_loader: ModelLoader):
        self.model = model_loader.model
        self.scaler = model_loader.scaler
        self.transformer = model_loader.transformer
        self.transformer_type = model_loader.transformer_type
        self.confidence_threshold = model_loader.confidence_threshold
        
        # Performance tracking
        self.fps = 0
        self.frame_times = []
        self.max_frame_times = 30
        
        print("✓ Classifier initialized")
    
    def classify_frame(self, frame: np.ndarray) -> Tuple[int, float, str]:
        """
        Classify a single frame
        Returns: (class_id, confidence, class_name)
        """
        try:
            start_time = time.time()
            
            # Extract features
            features = extract_features_single(frame)
            features_scaled = self.scaler.transform([features])
            
            # Apply dimensionality reduction if needed
            if self.transformer is not None:
                features_scaled = self.transformer.transform(features_scaled)
            
            # Predict with probability
            proba = self.model.predict_proba(features_scaled)[0]
            confidence = np.max(proba)
            pred = np.argmax(proba)
            
            # Apply rejection threshold
            if confidence < self.confidence_threshold:
                pred = 6  # Unknown
            
            class_name = CLASS_NAMES[pred]
            
            # Update FPS
            elapsed = time.time() - start_time
            self.frame_times.append(elapsed)
            if len(self.frame_times) > self.max_frame_times:
                self.frame_times.pop(0)
            self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times))
            
            return pred, confidence, class_name
        
        except Exception as e:
            print(f"⚠ Classification error: {e}")
            return 6, 0.0, "Error"
    
    def annotate_frame(self, frame: np.ndarray, class_id: int, 
                      confidence: float, class_name: str) -> np.ndarray:
        """Add classification overlay to frame"""
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        # Determine color based on confidence
        if class_id == 6 or confidence < self.confidence_threshold:
            color = CONFIG.COLOR_UNKNOWN
            status = "UNCERTAIN"
        elif confidence >= 0.8:
            color = CONFIG.COLOR_HIGH_CONF
            status = "HIGH CONFIDENCE"
        else:
            color = CONFIG.COLOR_LOW_CONF
            status = "MODERATE"
        
        # Main info box (top-left)
        box_height = 140
        cv2.rectangle(annotated, (0, 0), (400, box_height), 
                     CONFIG.COLOR_TEXT_BG, -1)
        cv2.rectangle(annotated, (0, 0), (400, box_height), color, 3)
        
        # Class name (large)
        cv2.putText(annotated, class_name, (15, 40),
                   CONFIG.FONT, 1.2, color, 3)
        
        # Confidence
        conf_text = f"Confidence: {confidence:.1%}"
        cv2.putText(annotated, conf_text, (15, 75),
                   CONFIG.FONT, 0.6, CONFIG.COLOR_TEXT, 2)
        
        # Status
        cv2.putText(annotated, status, (15, 105),
                   CONFIG.FONT, 0.5, color, 2)
        
        # Class ID
        id_text = f"ID: {class_id}"
        cv2.putText(annotated, id_text, (15, 130),
                   CONFIG.FONT, 0.5, CONFIG.COLOR_TEXT, 1)
        
        # FPS counter (top-right)
        if CONFIG.FPS_DISPLAY:
            fps_text = f"FPS: {self.fps:.1f}"
            fps_size = cv2.getTextSize(fps_text, CONFIG.FONT, 0.6, 2)[0]
            fps_x = w - fps_size[0] - 15
            
            cv2.rectangle(annotated, (fps_x - 10, 5), 
                         (w - 5, 40), CONFIG.COLOR_TEXT_BG, -1)
            cv2.putText(annotated, fps_text, (fps_x, 30),
                       CONFIG.FONT, 0.6, (0, 255, 255), 2)
        
        # Confidence bar (bottom)
        bar_width = int(w * 0.8)
        bar_height = 30
        bar_x = int(w * 0.1)
        bar_y = h - bar_height - 20
        
        # Background
        cv2.rectangle(annotated, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height),
                     CONFIG.COLOR_TEXT_BG, -1)
        
        # Filled portion
        filled_width = int(bar_width * confidence)
        cv2.rectangle(annotated, (bar_x, bar_y), 
                     (bar_x + filled_width, bar_y + bar_height),
                     color, -1)
        
        # Border
        cv2.rectangle(annotated, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height),
                     CONFIG.COLOR_TEXT, 2)
        
        # Threshold marker
        threshold_x = bar_x + int(bar_width * self.confidence_threshold)
        cv2.line(annotated, (threshold_x, bar_y - 5), 
                (threshold_x, bar_y + bar_height + 5),
                (255, 255, 255), 2)
        
        return annotated

# ============================================================================
# CAMERA MANAGER
# ============================================================================

class CameraManager:
    """Manage camera capture and display"""
    
    def __init__(self, camera_index: int = CONFIG.CAMERA_INDEX):
        print(f"Initializing camera {camera_index}...")
        
        self.cap = cv2.VideoCapture(camera_index)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_index}")
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.FRAME_HEIGHT)
        
        # Get actual resolution
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"✓ Camera opened: {self.width}x{self.height}")
        
        self.paused = False
        self.frame_count = 0
    
    def read_frame(self) -> Optional[np.ndarray]:
        """Read a frame from camera"""
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
            return frame
        return None
    
    def release(self):
        """Release camera resources"""
        if self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()
        print("✓ Camera released")

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def print_instructions():
    """Print usage instructions"""
    print("\n" + "="*70)
    print("MATERIAL STREAM IDENTIFICATION - REAL-TIME SYSTEM")
    print("="*70)
    print("\n📹 Camera Controls:")
    print("  • Press 'q' or ESC  - Quit application")
    print("  • Press 's'         - Save current frame")
    print("  • Press 'p'         - Pause/Unpause")
    print("  • Press 'r'         - Reset statistics")
    print("\n🎯 Classification:")
    print("  • Green   = High confidence (≥80%)")
    print("  • Orange  = Moderate confidence")
    print("  • Red     = Low confidence / Unknown")
    print("\n" + "="*70 + "\n")

def main():
    """Main application loop"""
    try:
        # Print instructions
        print_instructions()
        
        # Load model
        model_loader = ModelLoader(CONFIG.MODEL_FILE)
        
        # Initialize classifier
        classifier = RealtimeClassifier(model_loader)
        
        # Initialize camera
        camera = CameraManager()
        
        # Create window
        cv2.namedWindow(CONFIG.WINDOW_NAME, cv2.WINDOW_NORMAL)
        
        print("✓ System ready! Press 'q' to quit.\n")
        
        # Main loop
        paused = False
        saved_frame_count = 0
        
        while True:
            # Read frame
            if not paused:
                frame = camera.read_frame()
                if frame is None:
                    print("⚠ Failed to read frame")
                    break
                
                # Classify
                class_id, confidence, class_name = classifier.classify_frame(frame)
                
                # Annotate
                display_frame = classifier.annotate_frame(frame, class_id, 
                                                         confidence, class_name)
            
            # Show frame
            cv2.imshow(CONFIG.WINDOW_NAME, display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # 'q' or ESC
                print("\n👋 Shutting down...")
                break
            
            elif key == ord('s'):  # Save frame
                filename = f"classified_frame_{saved_frame_count:04d}.jpg"
                cv2.imwrite(filename, display_frame)
                print(f"💾 Saved: {filename}")
                saved_frame_count += 1
            
            elif key == ord('p'):  # Pause/unpause
                paused = not paused
                status = "PAUSED" if paused else "RESUMED"
                print(f"⏸ {status}")
            
            elif key == ord('r'):  # Reset stats
                classifier.frame_times = []
                print("🔄 Statistics reset")
            
            elif key == ord('h'):  # Help
                print_instructions()
        
        # Cleanup
        camera.release()
        print(f"\n✓ Processed {camera.frame_count} frames")
        print("✓ Application closed successfully")
    
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nMake sure the following files are in the same directory:")
        print(f"  • {CONFIG.MODEL_FILE}")
        print("  • scaler.pkl")
        print("  • (optional) pca_transformer.pkl or feature_selector.pkl")
    
    except RuntimeError as e:
        print(f"\n❌ Camera Error: {e}")
        print("\nTroubleshooting:")
        print("  1. Check if camera is connected")
        print("  2. Try different CAMERA_INDEX (0, 1, 2...)")
        print("  3. Close other apps using the camera")
        print("  4. Check camera permissions")
    
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()