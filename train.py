import argparse
import glob
import os
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import extract_features, FEATURE_NAMES, apply_log_transform

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")

def load_folder(folder):
    """Case-insensitive-filesystem-safe: on Windows, globbing both '*.jpg'
    and '*.JPG' matches the SAME file twice (Windows paths are
    case-insensitive), silently duplicating every image in the dataset and
    causing data leakage across CV folds (a duplicate can land in both the
    train and test fold, inflating accuracy). We dedupe by normalized
    absolute path before returning."""
    seen = set()
    paths = []
    for ext in IMG_EXTS:
        for p in glob.glob(os.path.join(folder, ext)):
            key = os.path.normcase(os.path.abspath(p))
            if key not in seen:
                seen.add(key)
                paths.append(p)
    return sorted(paths)


def build_dataset(real_dir, screen_dir):
    real_paths = load_folder(real_dir)
    screen_paths = load_folder(screen_dir)

    if len(real_paths) < 10 or len(screen_paths) < 10:
        raise ValueError(
            f"Found only {len(real_paths)} real and {len(screen_paths)} screen "
            "images. Collect at least ~50 of each (see assignment step 1) "
            "before training."
        )

    X, y, paths = [], [], []
    for p in real_paths:
        X.append(extract_features(p)); y.append(0); paths.append(p)
    for p in screen_paths:
        X.append(extract_features(p)); y.append(1); paths.append(p)

    return np.array(X), np.array(y), paths



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir", default="real")
    ap.add_argument("--screen_dir", default="screen")
    ap.add_argument("--out", default="model.joblib")
    args = ap.parse_args()

    print("Extracting features...")
    t0 = time.time()
    X, y, paths = build_dataset(args.real_dir, args.screen_dir)
    print(f"  {len(y)} images -> feature matrix {X.shape} in {time.time()-t0:.2f}s")
    X = apply_log_transform(X, FEATURE_NAMES) 
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0)

    print("\nRegularization sweep (L1):")
    best_l1_C, best_l1_score = None, -1
    for C in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
        clf = LogisticRegression(C=C, penalty="l1", solver="liblinear",
                                  class_weight="balanced", max_iter=2000)
        scores = cross_val_score(clf, Xs, y, cv=cv, scoring="accuracy")
        print(f"  C={C:<5} acc={scores.mean():.3f} (+/- {scores.std():.3f})")
        if scores.mean() > best_l1_score:
            best_l1_C, best_l1_score = C, scores.mean()

    print("\nRegularization sweep (L2):")
    best_l2_C, best_l2_score = None, -1
    for C in [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]:
        clf = LogisticRegression(C=C, penalty="l2",
                                  class_weight="balanced", max_iter=2000)
        scores = cross_val_score(clf, Xs, y, cv=cv, scoring="accuracy")
        print(f"  C={C:<5} acc={scores.mean():.3f} (+/- {scores.std():.3f})")
        if scores.mean() > best_l2_score:
            best_l2_C, best_l2_score = C, scores.mean()

    print(f"\nBest L1: C={best_l1_C} (acc={best_l1_score:.3f})")
    print(f"Best L2: C={best_l2_C} (acc={best_l2_score:.3f})")
    # ------------------------------------------------------------------

    logreg = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
    svm_rbf = SVC(kernel="rbf", C=2.0, probability=True, class_weight="balanced")
    rf = RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced", random_state=0)

    logreg_l1 = LogisticRegression(
        C=best_l1_C, penalty="l1", solver="liblinear",
        class_weight="balanced", max_iter=2000
    )

    ensemble = VotingClassifier(estimators=[
        ("logreg", logreg),
        ("svm", svm_rbf),
        ("rf", rf),
        
    ], voting="soft")

    candidates = {
        "logreg": logreg,
        "logreg_l1": logreg_l1,
        "svm_rbf": svm_rbf,
        "rf": rf,
        "ensemble": ensemble,
    }

    print("\nRepeated 5-fold (x10) cross-validated accuracy:")
    best_name, best_score, best_model = None, -1, None
    for name, clf in candidates.items():
        scores = cross_val_score(clf, Xs, y, cv=cv, scoring="accuracy")
        print(f"  {name:10s}: {scores.mean():.3f}  (+/- {scores.std():.3f})  n_folds_run={len(scores)}")
        if scores.mean() > best_score:
            best_name, best_score, best_model = name, scores.mean(), clf

    print(f"\nBest model: {best_name} (cv acc = {best_score:.3f}). Fitting on full dataset...")
    best_model.fit(Xs, y)

    if hasattr(best_model, "coef_"):
        print("\nFeature weights (|coef|, higher = more discriminative):")
        coefs = best_model.coef_[0]
        for name, c in sorted(zip(FEATURE_NAMES, coefs), key=lambda t: -abs(t[1])):
            print(f"  {name:22s} {c:+.3f}")

    joblib.dump({
        "model": best_model,
        "scaler": scaler,
        "model_name": best_name,
        "cv_accuracy": best_score,
        "feature_names": FEATURE_NAMES,
    }, args.out)
    print(f"\nSaved trained pipeline -> {args.out}")


if __name__ == "__main__":
    main()