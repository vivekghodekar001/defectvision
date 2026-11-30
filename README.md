<p align="center"><img src="assets/banner.png" alt="defectvision banner" width="100%"></p>

<h1 align="center">defectvision</h1>

<p align="center"><strong>Spot the defect. Prove it with metrics.</strong></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/defectvision/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://defectvision-seven.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://defectvision-seven.vercel.app">https://defectvision-seven.vercel.app</a></p>

defectvision classifies real steel-plate surface faults from the UCI Steel Plates Faults dataset (1,941 plates, 27 measurements, 7 fault classes). A random forest and a logistic-regression model are trained and compared on a stratified held-out split; the web tool scores real sample plates with the exported logistic model.

## Dataset

**UCI Steel Plates Faults** — Real steel-plate surface fault measurements (27 features, 7 fault classes). Source: https://archive.ics.uci.edu/dataset/198/steel+plates+faults

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| Random forest accuracy | 0.7984 |
| Random forest macro-F1 | 0.8091 |
| Logistic regression accuracy | 0.7284 |
| Test plates | 486 |

## Features

- Multiclass fault classification (7 classes)
- Random forest vs logistic regression comparison
- Feature-importance reporting
- Web inspector for real sample plates and custom feature values

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/defectvision.git
cd defectvision
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Limitations

Tabular plate measurements, not raw images; no defect localization. Class imbalance (Other_Faults dominates) caps macro-F1.

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
