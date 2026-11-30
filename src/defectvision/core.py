"""Steel-plate surface fault classification on the real UCI Steel Plates Faults dataset."""
import urllib.request
import numpy as np

FAULTS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00198/Faults.NNA"
CLASSES = ["Pastry", "Z_Scratch", "K_Scatch", "Stains", "Dirtiness", "Bumps", "Other_Faults"]
FEATURE_NAMES = [f"feature_{i+1}" for i in range(27)]

def parse_faults(text):
    rows = [list(map(float, l.split())) for l in text.splitlines() if l.strip()]
    data = np.array(rows)
    return data[:, :27], np.argmax(data[:, 27:], axis=1)

def load_steel_faults():
    req = urllib.request.Request(FAULTS_URL, headers={"User-Agent": "Mozilla/5.0"})
    return parse_faults(urllib.request.urlopen(req, timeout=120).read().decode())

def train_models(X=None, y=None):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    if X is None: X, y = load_steel_faults()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=3, stratify=y)
    rf = RandomForestClassifier(n_estimators=300, random_state=3).fit(Xtr, ytr)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
    return {"random_forest": {"accuracy": round(float(accuracy_score(yte, rf.predict(Xte))), 4),
                              "f1_macro": round(float(f1_score(yte, rf.predict(Xte), average="macro")), 4)},
            "logistic_regression": {"accuracy": round(float(accuracy_score(yte, lr.predict(sc.transform(Xte)))), 4),
                                    "f1_macro": round(float(f1_score(yte, lr.predict(sc.transform(Xte)), average="macro")), 4)},
            "n_test": int(len(yte))}


def export_rf_trees(model):
    """Export a random forest as compact arrays for browser-side inference."""
    trees = []
    for est in model.estimators_:
        t = est.tree_
        trees.append({
            "f": t.feature.tolist(),
            "th": [round(float(v), 5) for v in t.threshold],
            "l": t.children_left.tolist(),
            "r": t.children_right.tolist(),
            "v": [int(np.argmax(t.value[i][0])) for i in range(t.node_count)],
        })
    return trees
