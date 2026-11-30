<table align="center"><tr><td><img src="assets/logo.webp" alt="defectvision logo" width="96"></td><td>

# defectvision

**Steel fault inspection lab.**

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="defectvision banner" width="100%"></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/defectvision/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://defectvision-seven.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://defectvision-seven.vercel.app">https://defectvision-seven.vercel.app</a></p>

## Overview

Steel-plate surface-fault classification on 1,941 real plates across 7 fault classes. A 300-tree random forest reaches 0.798 held-out accuracy; an exported 80-tree forest runs directly in the browser so visitors can inspect real test plates and see tree-vote probabilities.

## Highlights

- Random forest 0.798 accuracy / 0.809 macro-F1 (held-out)
- Browser-side forest inference from exported tree arrays
- Confusion-matrix analysis and feature importance
- Top-3 class probabilities per plate
- Input-first: type all 27 plate measurements into input boxes and classify your plate

## Architecture

```mermaid
flowchart LR
  A[27 plate features] --> B[Random forest]
  B --> C[Tree votes]
  C --> D[Fault class + probabilities]
  E[Exported trees] --> B
```

## Dataset

| Field | Value |
| --- | --- |
| Name | UCI Steel Plates Faults |
| Source | https://archive.ics.uci.edu/dataset/198/steel+plates+faults |
| Size | 1941 |
| Notes | Real steel-plate surface fault measurements (27 features, 7 fault classes). |

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Random forest accuracy | 0.7984 |
| Random forest macro-F1 | 0.8091 |
| Browser forest accuracy | 0.7757 |
| Logistic accuracy | 0.7284 |
| Test plates | 486 |

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/defectvision.git
cd defectvision
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage

```python
from defectvision.core import load_steel_faults, train_models
X, y = load_steel_faults()
print(train_models(X, y))
```

## Project structure

```text
defectvision/
├── src/defectvision/        # core logic (dataset loaders, models, evaluation)
├── scripts/run_demo.py    # end-to-end demo on the real dataset
├── tests/test_core.py     # offline unit tests (no network)
├── index.html             # live interactive demo
├── assets/                # logo + banner
└── Dockerfile             # containerized run
```

## Design

The live demo uses a **Industrial brutalism with skeuomorphic lab panels** interface: a compact tabbed app shell (tool first, results and methods one tap away) so the working tool fits the viewport with minimal scrolling.

## Limitations

Tabular features only (the public release has no raw images); rare classes are hardest.

## Roadmap

- Expand automated tests around edge cases
- Add dataset versioning notes when upstream data changes
- Benchmark against one additional baseline

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
