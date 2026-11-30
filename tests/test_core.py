import numpy as np
from defectvision.core import parse_faults, train_models, CLASSES

def _fixture():
    rng = np.random.default_rng(0); rows = []
    for c in range(7):
        for _ in range(30):
            x = rng.normal(c, 0.3, 27); onehot = [1 if j == c else 0 for j in range(7)]
            rows.append(" ".join(map(str, list(x) + onehot)))
    return parse_faults("\n".join(rows))

def test_parse_shapes():
    X, y = _fixture()
    assert X.shape == (210, 27) and set(y) == set(range(7)) and len(CLASSES) == 7

def test_train_models_learns_fixture():
    X, y = _fixture(); m = train_models(X, y)
    assert m["random_forest"]["accuracy"] > 0.8 and m["n_test"] > 0

def test_metrics_in_range():
    X, y = _fixture(); m = train_models(X, y)
    for v in (m["random_forest"], m["logistic_regression"]):
        assert 0 <= v["accuracy"] <= 1 and 0 <= v["f1_macro"] <= 1
