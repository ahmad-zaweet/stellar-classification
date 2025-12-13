<p align="center">
  <img src="https://www.fingerprintdigitalmedia.com/wp-content/uploads/2014/08/sdss1.jpg" alt="SDSS Telescope" width="600"/>
</p>

<h1 align="center">Stellar Classification</h1>

<p align="center">
  <strong>Machine Learning Classification of Stars, Galaxies, and Quasars using SDSS Data</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#dataset">Dataset</a> •
  <a href="#methodology">Methodology</a> •
  <a href="#models">Models</a> •
  <a href="#results">Results</a> •
  <a href="#demo">Demo</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a>
</p>

---

## 🔭 Overview

This project classifies celestial objects into **stars**, **galaxies**, and **quasars** based on their spectral characteristics. It leverages data from the [Sloan Digital Sky Survey (SDSS)](https://www.sdss.org/) Data Release 18 (DR18).

The SDSS telescope at Apache Point Observatory uses a photometric system with 5 optical filters (u, g, r, i, z) to capture data at different wavelengths, which - combined with redshift and spatial coordinates - allows for the distinction between different types of celestial bodies.

### Key Features

- **Data Source**: Spectroscopy data from SDSS DR18 (~500,000 observations).
- **Performance**: Achieved **98.9% accuracy** using a finetuned LightGBM model.
- **Analysis**: Includes Exploratory Data Analysis (EDA), outlier detection, and feature selection.
- **Deployment**: Provides an interactive Gradio demo for real-time inference.

---

## 📊 Dataset

The dataset comprises approximately 500,000 observations from SDSS DR18.

### Input Features

| Feature | Description |
|---------|-------------|
| `alpha` | Right Ascension angle (J2000 epoch) |
| `delta` | Declination angle (J2000 epoch) |
| `u` | Ultraviolet filter |
| `g` | Green filter |
| `r` | Red filter |
| `i` | Near Infrared filter |
| `z` | Infrared filter |
| `redshift` | Redshift value (wavelength increase) |

### Target Classes

| Class | ID | Description |
|-------|----|-------------|
| **GALAXY** | 0 | Galaxies |
| **STAR** | 1 | Stars |
| **QSO** | 2 | Quasars (Quasi-Stellar Objects) |

---

## 🔬 Methodology

### 1. Data Cleaning

- **Identifier Removal**: Removed columns irrelevant to classification: `obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `fiber_ID`.
- **Metadata Removal**: Dropped `plate` and `MJD` (Modified Julian Date) to focus purely on physical properties.
- **Outlier Removal**: Applied **Local Outlier Factor (LOF)** to identify and remove anomalous data points.

### 2. Feature Engineering

- **Label Encoding**: Converted class labels to numeric format (0, 1, 2).
- **Scaling**: Applied **StandardScaler** and **MinMaxScaler** for model comparison.
- **Balancing**: Addressed class imbalance using **SMOTEENN** (Synthetic Minority Over-sampling Technique + Edited Nearest Neighbours).
- **Selection**: Utilized **SelectKBest** (ANOVA F-value) to analyze feature importance.

---

## 🤖 Models

Several machine learning algorithms were trained and evaluated:

| Model | Description |
|-------|-------------|
| **Multinomial Logistic Regression** | Baseline linear model. |
| **Linear SVC** | Support Vector Classifier. |
| **Decision Tree** | Interpretable tree-based model. |
| **Random Forest** | Ensemble bagging method. |
| **LightGBM** | Gradient boosting framework (Best Performance). |

---

## 📈 Results

### Performance Summary

| Model | Accuracy | Precision | Recall |
|-------|----------|-----------|--------|
| Decision Tree | ~98.5% | ~98.5% | ~98.5% |
| Finetuned LightGBM | ~98.7% | ~98.7% | ~98.7% |
| LightGBM | ~99.2% | ~99.2% | ~99.2% |
| Linear SVC | ~97.5% | ~97.6% | ~97.5% |
| Logistic Regression | ~98.1% | ~98.1% | ~98.1% |
| **Random Forest** | **~99.5%** | **~99.5%** | **~99.5%** |

The **Random Forest** model outperformed others, leveraging the `redshift` feature as a primary discriminator alongside photometric bands.

---

## 🎮 Demo

An interactive **Gradio** web interface is included in the notebook, allowing users to input feature values manually and receive a classification prediction.

---

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- Jupyter Notebook / Lab

### Setup

```bash
# Clone the repository
git clone https://github.com/AhmadZaweet/stellar-classification.git
cd stellar-classification

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
# OR manually:
pip install numpy pandas seaborn matplotlib scikit-learn lightgbm imbalanced-learn gradio joblib prettytable yellowbrick termcolor
```

---

## 🚀 Usage

### Running the Analysis

Open the Jupyter Notebook to explore the EDA, training process, and evaluation:

```bash
jupyter notebook stellar-classification.ipynb
```

### Inference with Trained Model

The trained LightGBM model is saved and can be loaded for predictions:

```python
import joblib
import pandas as pd

# Load the model
model = joblib.load('models/LGBMClassifier.bz2')

# Prepare input data (Example: Galaxy)
# Order: alpha, delta, u, g, r, i, z, redshift
sample_data = pd.DataFrame([{
    'alpha': 135.0,
    'delta': 32.5,
    'u': 21.0, 
    'g': 20.0,
    'r': 19.0,
    'i': 18.5,
    'z': 18.0,
    'redshift': 0.05
}])

# Predict
prediction = model.predict(sample_data)[0]
class_map = {0: 'GALAXY', 1: 'STAR', 2: 'QSO'}
print(f"Predicted Class: {class_map[prediction]}")
```

---

## 📁 Project Structure

```
stellar-classification/
├── stellar-classification.ipynb   # Analysis and Modeling Notebook
├── data/
│   └── sdss-18-classification.csv # Dataset
├── models/
│   └── LGBMClassifier.bz2         # Trained LightGBM Model
├── images/                        # Plots and Figures
├── stellar-objects-classification-results.csv
├── license.txt
└── README.md
```

---

## 🛠️ Technologies

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-A03333?style=flat)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)

---

## 📚 References

- [Sloan Digital Sky Survey (SDSS)](https://www.sdss.org/)
- [SDSS DR18 Key Findings](https://www.sdss.org/dr18/)

---

## 📄 License

This project is licensed under the GPL 3.0 License - see the [license.txt](license.txt) file for details.
