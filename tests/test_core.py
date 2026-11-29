import numpy as np
from defectvision.core import make_images, extract_features, evaluate

def test_images_shapes():
    X, y = make_images(n_per_class=10)
    assert X.shape == (20, 24, 24) and set(y) == {0, 1}

def test_feature_dim():
    X, _ = make_images(n_per_class=5)
    assert extract_features(X).shape == (10, 12)

def test_evaluate_reasonable():
    res = evaluate()
    assert res["accuracy"] >= 0.8 and res["n_test"] == 75
