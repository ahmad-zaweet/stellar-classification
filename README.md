---
title: Stellar Classification
emoji: 🌌
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: "6.10.0"
python_version: "3.12"
app_file: app.py
pinned: false
---

![Stellar Classification Cover Image](images/stellar-classfication-cover-image.png)

# Stellar Classification

[![pipeline status](https://gitlab.com/AhmadZaweet/stellar-classification/badges/main/pipeline.svg)](https://gitlab.com/AhmadZaweet/stellar-classification/-/commits/main)
[![coverage report](https://gitlab.com/AhmadZaweet/stellar-classification/badges/main/coverage.svg)](https://gitlab.com/AhmadZaweet/stellar-classification/-/commits/main)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face-FFD21E)](https://huggingface.co/spaces/AhmadZaweet/stellar-classification)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-A03333?style=for-the-badge&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

## Table of Contents

- [Overview](#-overview)
- [Key Objectives](#-key-objectives)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#-prerequisites)
  - [Local Development Setup](#️-local-development-setup)
  - [Running with Docker](#-running-with-docker)
- [Available Scripts](#️-available-scripts)
- [Testing](#-testing)
- [Demo](#-demo)
- [Python API](#-python-api)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)

---

## 📖 Overview

This repository contains the source code for the **Stellar Classification** project, a production-grade machine learning system that classifies celestial objects — **stars**, **galaxies**, and **quasars** — from photometric measurements. It leverages spectroscopy data from the [Sloan Digital Sky Survey (SDSS)](https://www.sdss.org/) Data Release 18 (DR18), comprising approximately 500,000 observations captured across 5 optical filters.

The project is architected with production engineering in mind: a modular `src/` package, ONNX model export for portable inference, a containerised deployment via Docker, a CI/CD pipeline, and an interactive Gradio web demo. From raw SDSS photometry to a live classification endpoint, this codebase demonstrates the full lifecycle of an applied ML system.

## 🎯 Key Objectives

- **Deliver High-Accuracy Classification**: Achieve state-of-the-art performance on the 3-class celestial object problem using gradient boosting and ensemble methods.
- **Ensure Reproducible Pipelines**: Drive every preprocessing step, feature list, and model path through `config/config.yaml` — no magic constants in code.
- **Support Portable Inference**: Export the trained model to ONNX (opset 18) so inference runs without a Python ML stack via ONNX Runtime.
- **Promote Code Quality**: Enforce consistency with Ruff (lint + format), pytest coverage, and a pre-commit hook to keep the codebase clean.
- **Enable Easy Exploration**: Provide an interactive Gradio web demo so users can probe the model in real time without writing a single line of code.

## 📊 Dataset

The dataset comprises approximately 500,000 observations from SDSS DR18.

### Input Features

| Feature | Description |
| ------- | ----------- |
| `g` | Green filter magnitude |
| `r` | Red filter magnitude |
| `i` | Near Infrared filter magnitude |
| `z` | Infrared filter magnitude |
| `redshift` | Redshift value (wavelength increase due to recession velocity) |

> `alpha`, `delta`, `u`, and survey metadata columns are dropped during preprocessing as they do not contribute to classification.

### Target Classes

| Class | ID | Description |
| ----- | -- | ----------- |
| **GALAXY** | 0 | Extended sources — gravitationally bound systems of stars |
| **STAR** | 1 | Point sources within the Milky Way |
| **QSO** | 2 | Quasars — extremely luminous active galactic nuclei |

## 🔬 Methodology

### 1. Data Cleaning

- **Identifier Removal**: Dropped survey bookkeeping columns (`obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `fiber_ID`, `plate`, `MJD`) that carry no physical signal.
- **Outlier Detection**: Applied **Local Outlier Factor (LOF)** (`n_neighbors=20`, threshold `−1.5`) to flag and remove anomalous observations before training.

### 2. Feature Engineering

- **Label Encoding**: Mapped class strings to integers (`GALAXY=0`, `STAR=1`, `QSO=2`).
- **Scaling**: Applied **MinMaxScaler** on the final feature set; `StandardScaler` was also evaluated during model selection.
- **Class Balancing**: Addressed imbalance with **SMOTEENN** — synthetic oversampling of minority classes followed by Edited Nearest Neighbours cleaning.
- **Feature Selection**: Used **SelectKBest** (ANOVA F-value) to confirm that `redshift` and photometric bands (`g`, `r`, `i`, `z`) carry the most discriminative signal.

## 📈 Results

### Performance Summary

| Model | Accuracy | Precision | Recall |
| ----- | -------- | --------- | ------ |
| Logistic Regression | ~98.1% | ~98.1% | ~98.1% |
| Linear SVC | ~97.5% | ~97.6% | ~97.5% |
| Decision Tree | ~98.5% | ~98.5% | ~98.5% |
| Finetuned LightGBM | ~98.7% | ~98.7% | ~98.7% |
| LightGBM | ~99.2% | ~99.2% | ~99.2% |
| **Random Forest** | **~99.5%** | **~99.5%** | **~99.5%** |

The **Random Forest** model achieved the highest performance overall. The `redshift` feature is the dominant discriminator, with photometric bands providing complementary signal — particularly for separating quasars from galaxies at intermediate redshifts.

## 📂 Project Structure

The project follows a clean modular layout, with a strict separation between inference logic, configuration, scripts, and the web interface.

```text
stellar-classification/
├── src/
│   ├── inference.py        — StellarPredictor: ONNX + LightGBM backends
│   ├── preprocess.py       — Preprocessor: clean, outlier removal, balance, scale
│   ├── utils.py            — load_config(), setup_logging()
│   └── ui_assets.py        — Gradio content constants (CLASS_META, descriptions)
├── scripts/
│   └── export_onnx.py      — LightGBM → ONNX export with parity verification
├── tests/
│   ├── test_utils.py
│   ├── test_preprocess.py
│   ├── test_inference.py
│   └── test_onnx_export.py
├── config/
│   └── config.yaml         — single source of truth: paths, features, params
├── models/
│   ├── LGBMClassifier.bz2  — trained LightGBM model (joblib)
│   └── LGBMClassifier.onnx — ONNX export (opset 18)
├── data/
│   └── sdss-18-classification.csv   — raw SDSS DR18 data (gitignored)
├── app.py                  — Gradio web demo
├── main.py                 — CLI entry point
├── Makefile                — convenience targets for all common tasks
├── Dockerfile
├── docker-compose.yml
├── environment.yml
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

You can run this project locally using Mamba/Micromamba, or use Docker for an isolated, production-like environment.

### 📦 Prerequisites

Ensure the following tools are installed on your system.

| Tool | Purpose | Recommended Version |
| ---- | ------- | ------------------- |
| `Python` | Runtime | `3.12.x` |
| `Mamba` / `Micromamba` | Environment & package manager | latest |
| `git` | Version control | latest |
| `Docker` | Containerisation (optional) | latest |

### 🖥️ Local Development Setup

Follow these steps to get the application running on your local machine.

1. **Clone the Repository**

   ```bash
   git clone https://gitlab.com/AhmadZaweet/stellar-classification.git
   cd stellar-classification
   ```

2. **Create and Activate the Environment**

   ```bash
   make install
   mamba activate stellar-env
   ```

   For development (also installs pre-commit hooks):

   ```bash
   make install-dev
   mamba activate stellar-env
   ```

3. **Run the Web Demo**

   ```bash
   make demo
   ```

   The Gradio interface will be available at `http://localhost:7860`.

4. **Run CLI Inference**

   ```bash
   make run
   ```

   Or pass arguments directly:

   ```bash
   mamba run -n stellar-env python main.py --g 20.0 --r 19.0 --i 18.5 --z 18.0 --redshift 0.05
   ```

### 🐳 Running with Docker

1. **Launch the Web Demo**

   ```bash
   make docker
   ```

   The Gradio interface will be available at `http://localhost:7860`.

2. **Run CLI Inference in a Container**

   ```bash
   make docker-cli
   ```

3. **Stop the Application**

   ```bash
   docker compose down
   ```

## ✔️ Available Scripts

All common tasks are available as `make` targets for convenience.

| Command | Description |
| ------- | ----------- |
| `make install` | Create and update the Mamba environment from `environment.yml`. |
| `make install-dev` | Same as `install`, plus install pre-commit hooks. |
| `make run` | Run CLI inference with the built-in demo sample. |
| `make demo` | Launch the Gradio web demo at `http://localhost:7860`. |
| `make test` | Run the full test suite with coverage report. |
| `make lint` | Check code style with Ruff (no auto-fix). |
| `make lint-fix` | Auto-fix lint issues and format with Ruff. |
| `make types` | Run static type checking with mypy. |
| `make export-onnx` | Export the trained LightGBM model to ONNX and verify numerical parity. |
| `make docker` | Build and launch the Gradio demo via Docker Compose. |
| `make docker-cli` | Run `main.py` inside the Docker container. |
| `make clean` | Remove `__pycache__`, `.pyc` files, and tool caches. |

## 🧪 Testing

This project uses **pytest** for unit and integration tests.

```bash
# Run the full test suite with coverage
make test

# Run a specific test module
mamba run -n stellar-env pytest tests/test_inference.py
```

The CI pipeline runs the full test suite on every push. Coverage is reported automatically via the GitLab coverage badge.

## 🎮 Demo

**[Try it live on Hugging Face Spaces →](https://huggingface.co/spaces/AhmadZaweet/stellar-classification)**

An interactive **Gradio** web app (`app.py`) lets you dial in photometric filter values and get a real-time classification powered by the ONNX model. Each result includes the predicted class, a confidence indicator, and a brief description of the celestial object type.

To run locally:

```bash
make demo
# Open http://localhost:7860
```

## 💻 Python API

`StellarPredictor` accepts either a single `dict` (keys = feature names) or a `pd.DataFrame` with the correct columns — it always reorders columns via `config["features"]` before inference.

```python
from src.inference import StellarPredictor
from src.utils import load_config

config = load_config("config/config.yaml")
predictor = StellarPredictor(config)

# Single sample
result = predictor.predict({"g": 20.0, "r": 19.0, "i": 18.5, "z": 18.0, "redshift": 0.05})
print(result)  # ['GALAXY']

# Batch inference from a DataFrame
import pandas as pd
df = pd.read_csv("observations.csv")
predictions = predictor.predict(df)
print(predictions)  # ['GALAXY', 'STAR', 'QSO', ...]
```

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. **Fork the repository.**
2. **Create a feature branch:** `git checkout -b feature/your-feature-name`
3. **Make your changes.**
4. **Ensure tests pass:** `make test`
5. **Lint your code:** `make lint`
6. **Commit your changes:** `git commit -m 'Add some feature'`
7. **Push to your branch:** `git push origin feature/your-feature-name`
8. **Submit a merge request.**

Please update or add tests as appropriate and follow the existing code style enforced by Ruff.

## 📜 License

This project is licensed under the **GPL-3.0**. See the [LICENSE](LICENSE) file for the full license text.

## 🙌 Acknowledgments

- [Sloan Digital Sky Survey (SDSS)](https://www.sdss.org/) — for making DR18 publicly available.
- [LightGBM](https://lightgbm.readthedocs.io/) — fast, distributed gradient boosting framework.
- [scikit-learn](https://scikit-learn.org/) — backbone of the preprocessing and evaluation pipeline.
- [ONNX Runtime](https://onnxruntime.ai/) — portable, high-performance model inference.
- [Gradio](https://www.gradio.app/) — rapid ML demo tooling.
- [imbalanced-learn](https://imbalanced-learn.org/) — SMOTEENN implementation for class balancing.
