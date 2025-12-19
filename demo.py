import argparse
import pickle
from pathlib import Path
import cv2
import numpy as np
from features import extract_features_single
from config import CONFIG, class_names
from utils import logger


class DemoClassifier:
    def __init__(self, model, scaler, pca, use_pca, config):
        self.model = model
        self.scaler = scaler
        self.pca = pca
        self.use_pca = use_pca
        self.config = config
        logger.log('classifier initialized')

    def classify(self, frame):
        features = extract_features_single(frame)
        features_scaled = self.scaler.transform([features])
        if self.use_pca:
            features_scaled = self.pca.transform(features_scaled)
        proba = self.model.predict_proba(features_scaled)[0]
        confidence = float(np.max(proba))
        pred = int(np.argmax(proba))
        if confidence < self.config['confidence_threshold']:
            return 6, confidence, 'Unknown'
        return pred, confidence, class_names.get(pred, 'Unknown')

    def annotate_frame(self, frame, pred, confidence, class_name):
        annotated = frame.copy()
        cv2.rectangle(annotated, (10, 10), (400, 100), (0, 0, 0), -1)
        cv2.rectangle(annotated, (10, 10), (400, 100), (255, 255, 255), 2)
        color = (0, 255, 0) if confidence >= self.config['confidence_threshold'] else (0, 165, 255)
        cv2.putText(annotated, f"Class: {class_name}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 2)
        cv2.putText(annotated, f"Confidence: {confidence:.2%}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return annotated


def main(args):
    run_dir = Path(args.run_dir)
    with open(run_dir / 'best_model_complete.pkl', 'rb') as f:
        artifacts = pickle.load(f)

    model = artifacts['best_model']
    scaler = artifacts['scaler']
    pca = artifacts['pca']
    use_pca = artifacts['use_pca']

    classifier = DemoClassifier(model, scaler, pca, use_pca, artifacts['config'])

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(args.image)
        pred, conf, name = classifier.classify(img)
        annotated = classifier.annotate_frame(img, pred, conf, name)
        cv2.imwrite(str(run_dir / 'demo.png'), annotated)
        logger.log(f"Saved demo image to {run_dir / 'demo.png'}")
    else:
        cam = cv2.VideoCapture(args.camera)
        if not cam.isOpened():
            raise RuntimeError('Cannot open camera')
        while True:
            ret, frame = cam.read()
            if not ret:
                break
            pred, conf, name = classifier.classify(frame)
            annotated = classifier.annotate_frame(frame, pred, conf, name)
            cv2.imshow('MSIS Demo', annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cam.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, required=True, help='Path to run artifacts')
    parser.add_argument('--image', type=str, help='Single image to classify')
    parser.add_argument('--camera', type=int, default=0, help='Camera index for live demo')
    args = parser.parse_args()
    main(args)