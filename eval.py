import argparse
import pickle
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from config import training_classes
from utils import logger


def load_artifacts(run_dir: Path):
    with open(run_dir / 'best_model_complete.pkl', 'rb') as f:
        artifacts = pickle.load(f)
    return artifacts


def main(args):
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    artifacts = load_artifacts(run_dir)
    # Attempt to load metadata and display simple summary
    if (run_dir / 'metadata.json').exists():
        with open(run_dir / 'metadata.json') as f:
            metadata = json.load(f)
        print(json.dumps(metadata, indent=2))
    else:
        logger.log('No metadata.json found', 'WARNING')

    logger.log(f"Artifacts loaded from {run_dir}")
    logger.log('If you want to re-create plots, run training with --output_dir pointing to desired folder.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run_dir', type=str, required=True, help='Path to a saved run folder (e.g. runs/20250101_120000)')
    args = parser.parse_args()
    main(args)