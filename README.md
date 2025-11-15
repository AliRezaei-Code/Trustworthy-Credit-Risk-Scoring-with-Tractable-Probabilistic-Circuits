# Trustworthy Credit Risk Scoring with Tractable Probabilistic Circuits

This project explores trustworthy credit risk scoring on the Home Credit Default Risk dataset by combining strong discriminative baselines with generative Probabilistic Circuits / Sum Product Networks (SPNs). The goal is to compare LightGBM and a tabular neural network against an SPN-style model with a focus on accuracy, calibration, and robustness / OOD behavior. The codebase is organized as a reusable Python package so components can be extended for research or production prototypes.

## Project Highlights
- Clean Python package in `src/credit_risk_pgm` with modular data, model, and evaluation layers.
- Baseline models: LightGBM gradient boosting and a simple feedforward neural network.
- Probabilistic Circuit model leveraging the `spflow` library for tractable density estimation and calibrated predictions.
- Emphasis on trustworthy ML practices such as calibration curves, expected calibration error (ECE), and OOD diagnostics.

## Getting Started
1. Create and activate a Python 3.10+ environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place the Home Credit Default Risk CSVs under `data/raw/home_credit_default_risk/` (the Kaggle download should already contain files like `application_train.csv`).

## Usage
Train the baseline models and evaluate them via the provided CLI entry points (all commands assume the project root working directory):

```bash
# Train LightGBM baseline
python -m credit_risk_pgm.cli.train_lightgbm

# Train neural network baseline (requires PyTorch)
python -m credit_risk_pgm.cli.train_nn

# Train Probabilistic Circuit SPN model (requires spflow)
python -m credit_risk_pgm.cli.train_pc

# Evaluate all available models on the test split
python -m credit_risk_pgm.cli.evaluate_all
```

Generated models are stored under `models/`, evaluation reports under `reports/`, and processed datasets under `data/processed/`.

## Repository Layout
```
.
├── data/
│   ├── raw/home_credit_default_risk/
│   └── processed/
├── notebooks/01_eda_home_credit.ipynb
├── src/credit_risk_pgm/
│   ├── data/
│   ├── models/
│   ├── evaluation/
│   ├── cli/
│   └── ...
└── requirements.txt
```

Refer to the individual module docstrings for additional details on configuration, preprocessing, and evaluation APIs.
