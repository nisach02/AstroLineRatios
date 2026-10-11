# AstroLineRatios: ML Prediction of Emission Line Ratios

A professional machine learning pipeline for predicting astronomical emission line ratios based on Cloudy photoionization simulations. This project leverages Gradient Boosting Regressors to map physical parameters (Ionization, Density, Metallicity) to observed emission line intensities, matching the high standards of JWST diagnostic diagnostics.

## 🚀 Overview

This repository provides a complete toolkit for:
- **Preprocessing**: Parsing Cloudy `.output` grids into structured ML datasets.
- **Training**: Building high-precision Gradient Boosting models with optimized hyperparameters.
- **Inference**: Predicting line ratios for arbitrary physical conditions.
- **Visualization**: Generating professional 2D mesh grids that replicate the style of astronomical publications (e.g., `jwst_ratiosV12.py`).

## 📊 Performance
- **Validation R² Score**: `0.9324`
- **Mean Absolute Error (log space)**: `0.496`
- **Visual Accuracy**: High-fidelity reproduction of non-linear trends in Ionization Parameter ($U$) and Density ($n_H$).

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/nischal-acharya27/AstroLineRatios.git
cd AstroLineRatios

# Install dependencies
pip install -r requirements.txt
```

## 📂 Project Structure

- `data_preprocess.py`: Crawls `CloudyOutput/`, parses headers/tables, and scales features.
- `train_model.py`: Automates model training with `GradientBoostingRegressor`.
- `predict_ratios.py`: A utility class for easy on-the-fly line ratio predictions.
- `plot_comparison.py`: Generates visual validation grids comparing simulations vs. ML.

## 🏁 Usage

1. **Preprocess Data**:
   ```bash
   python data_preprocess.py
   ```
2. **Train Model**:
   ```bash
   python train_model.py
   ```
3. **Visualize Grids**:
   ```bash
   python plot_comparison.py
   ```

## 🔭 Scientific Context

The models reproduce line emission trends for various SED families including:
- `Jin12_mid`: Accretion disk models.
- `lopez24`: Recent UV-dominated SEDs.
- `n4594+AD`: Composite Sombrero galaxy models.

The diagnostic grids support major JWST lines including [Ar III], [Ar II], [Ne V], [Ne II], [O IV], and more.

---
*Developed for advanced astronomical spectroscopic analysis.*
