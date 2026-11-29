import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split

def make_images(n_per_class=150, size=24, seed=3):
    # Synthetic grayscale images: class 1 contains a dark defect blob/scratch.
    rng = np.random.default_rng(seed)
    X, y = [], []
    for label in (0, 1):
        for _ in range(n_per_class):
            img = rng.normal(0.55, 0.07, (size, size))
            if label == 1:
                r, c = rng.integers(4, size - 4, 2)
                img[r - 2:r + 3, c - 2:c + 3] -= rng.uniform(0.12, 0.38)
            X.append(np.clip(img, 0, 1)); y.append(label)
    return np.array(X), np.array(y)

def extract_features(images):
    feats = []
    for img in images:
        gx = np.abs(np.diff(img, axis=1)); gy = np.abs(np.diff(img, axis=0))
        feats.append([img.mean(), img.std(), img.min(), img.max(),
                      gx.mean(), gy.mean(), gx.max(), gy.max(),
                      np.percentile(img, 5), np.percentile(img, 95),
                      float((img < 0.35).mean()), float((img > 0.7).mean())])
    return np.array(feats)

def evaluate(seed=3):
    X, y = make_images(seed=seed)
    F = extract_features(X)
    Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.25, random_state=seed, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, random_state=seed).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    return {"accuracy": round(float(accuracy_score(yte, pred)), 4),
            "f1": round(float(f1_score(yte, pred)), 4),
            "confusion_matrix": confusion_matrix(yte, pred).tolist(),
            "n_train": int(len(ytr)), "n_test": int(len(yte))}
