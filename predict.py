"""
predict.py
----------
Usage:
    python predict.py some_image.jpg
    -> prints a single float in [0, 1]:  0 = real photo, 1 = photo of a screen

Loads the trained pipeline (model.joblib, produced by train.py), extracts the
same handcrafted feature vector used at training time, and prints the
screen-recapture probability.
"""

import sys
import time

import joblib
import numpy as np
from features import extract_features, FEATURE_NAMES, apply_log_transform
IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
MODEL_PATH = "model.joblib"


def load_pipeline(path=MODEL_PATH):
    bundle = joblib.load(path)
    return bundle["model"], bundle["scaler"]


def predict(image_path, model=None, scaler=None):
    if model is None or scaler is None:
        model, scaler = load_pipeline()
    feats = extract_features(image_path).reshape(1, -1)
    feats = apply_log_transform(feats, FEATURE_NAMES) 
    feats_scaled = scaler.transform(feats)
    prob_screen = float(model.predict_proba(feats_scaled)[0, 1])
    return prob_screen


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py some_image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]

    t0 = time.time()
    model, scaler = load_pipeline()
    load_ms = (time.time() - t0) * 1000

    predict(image_path, model, scaler)
    times = []
    for _ in range(10):
        t0 = time.time()
        score = predict(image_path, model, scaler)
        times.append((time.time() - t0) * 1000)

    print(f"{score:.4f}")
    print(f"[debug] model_load={load_ms:.1f}ms  "
          f"inference_avg={np.mean(times):.1f}ms  "
          f"inference_min={np.min(times):.1f}ms", file=sys.stderr)