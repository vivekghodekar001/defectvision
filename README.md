<p align="center"><img src="assets/banner.png" alt="defectvision banner" width="100%"></p>

<h1 align="center">defectvision</h1>
<p align="center"><b>Image defect classification on synthetic grayscale images — handcrafted features plus a random-forest classifier with a full evaluation report.</b></p>

<p align="center">
  <a href="https://github.com/vivekghodekar001/defectvision/actions/workflows/ci.yml"><img src="https://github.com/vivekghodekar001/defectvision/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <a href="https://defectvision-seven.vercel.app"><img src="https://img.shields.io/badge/demo-live-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <b>Live demo:</b> <a href="https://defectvision-seven.vercel.app">https://defectvision-seven.vercel.app</a></p>

## Features
- Synthetic image generator: normal surfaces vs. dark defect blobs (NumPy, seeded)
- 12 handcrafted features (intensity stats, gradient strength, percentiles, threshold fractions)
- Random-forest classifier with stratified train/test split
- Evaluation report: accuracy, F1, confusion matrix

## Architecture
```text
synthetic images ─► feature extraction (12 features) ─► random forest
                                                              │
test split ─────────────────────────────────────► accuracy / F1 / confusion matrix
```

## Quickstart
```bash
git clone https://github.com/vivekghodekar001/defectvision.git
cd defectvision
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage
```python
from defectvision.core import evaluate
evaluate()  # -> {"accuracy": ..., "f1": ..., "confusion_matrix": [[...]], ...}
```

## Results (measured)
300 synthetic 24×24 images (150 per class), 225 train / 75 test (seed 3):

| Metric | Value |
|---|---:|
| Accuracy | 0.9867 |
| F1 | 0.9863 |
| Confusion matrix | [[38, 0], [1, 36]] |

Tests: 3 passed.

## Limitations
- Images are synthetic and the defect signal is strong; real factory imagery is far noisier
- Handcrafted features, not a CNN — chosen for transparency and speed
- Single defect type (dark blob); no localization/segmentation

## Roadmap
- CNN baseline comparison on the same synthetic benchmark
- Multiple defect types (scratch, stain, crack) and augmentation
- Grad-CAM-style feature importance reporting

## Tech stack
Python, NumPy, scikit-learn, pytest. MIT license.

---

<p align="right"><sub>Demo project · synthetic/bundled data · metrics measured from local runs</sub></p>
