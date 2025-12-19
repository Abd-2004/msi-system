import zipfile
import os
import cv2
from datetime import datetime
from pathlib import Path
import shutil

class Logger:
    """Simple logger to collect messages and save to file."""
    def __init__(self):
        self.logs = []
        self.start_time = datetime.now()

    def log(self, message: str, level: str = "INFO"):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = f"[{timestamp}] [{level}] {message}"
        self.logs.append(log_entry)
        print(log_entry)

    def save(self, filename: str = "training_log.txt"):
        with open(filename, 'w') as f:
            f.write("\n".join(self.logs))
        print(f"Log saved to {filename}")


logger = Logger()


def validate_image(img_path: str) -> bool:
    """Validate image file is readable and not corrupt"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return False
        if img.size == 0:
            return False
        return True
    except Exception:
        return False


def safe_extract_zip(zip_path: str, extract_path: str) -> None:
    """Safely extract zip file with path traversal protection"""
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        for member in zip_ref.namelist():
            if '..' in member or member.startswith('/'):
                raise ValueError(f"Unsafe path detected: {member}")
        zip_ref.extractall(extract_path)
    logger.log(f"Safely extracted {zip_path} to {extract_path}")

def copy_latest_run_to_msis(
    runs_dir: str = "runs",
    msis_dir: str = "msis",
    files_to_copy = ("best_model_complete.pkl", "scaler.pkl")):

    runs_path = Path(runs_dir)
    if not runs_path.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    # Find latest run by folder name (timestamps sort lexicographically)
    run_dirs = [d for d in runs_path.iterdir() if d.is_dir()]
    if not run_dirs:
        raise FileNotFoundError("No run directories found")

    latest_run = sorted(run_dirs)[-1]
    logger.log(f"Latest run detected: {latest_run}")

    msis_path = Path(msis_dir)
    msis_path.mkdir(parents=True, exist_ok=True)

    for filename in files_to_copy:
        src = latest_run / filename
        if not src.exists():
            logger.log(f"Missing file in run: {src}", "WARNING")
            continue

        dst = msis_path / filename
        shutil.copy2(src, dst)
        logger.log(f"Copied {src} -> {dst}", "SUCCESS")
