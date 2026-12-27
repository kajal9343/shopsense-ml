import os
import json
import logging
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure directories exist
for p in [DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Logger setup
def get_logger(name: str = "ShopSense", log_file: str = None, log_level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    level = getattr(logging, log_level.upper(), logging.INFO) if isinstance(log_level, str) else log_level
    logger.setLevel(level)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        if log_file:
            log_path = Path(log_file)
            if not log_path.is_absolute():
                log_path = REPORTS_DIR / log_file
            fh = logging.FileHandler(log_path, encoding="utf-8")
            fh.setFormatter(formatter)
            logger.addHandler(fh)
    return logger

logger = get_logger()

def save_model(obj, filename: str):
    path = MODELS_DIR / filename
    joblib.dump(obj, path)
    logger.info(f"Model saved to {path}")
    return path

def load_model(filename: str):
    path = MODELS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}")
    return joblib.load(path)

def save_json(data: dict, filename: str):
    path = REPORTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)
    logger.info(f"Report saved to {path}")
    return path

def load_json(filename: str) -> dict:
    path = REPORTS_DIR / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
