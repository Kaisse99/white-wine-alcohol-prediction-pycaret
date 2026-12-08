# White Wine Alcohol Prediction with PyCaret

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kaisse99/white-wine-alcohol-prediction-pycaret/blob/main/white_wine_alcohol_regression.ipynb)

A machine learning research project on predicting the **alcohol content (% vol)** of white wines from their lab measurements, built with the [PyCaret](https://pycaret.org/) low-code machine learning library.

**Video presentation:** https://youtu.be/FYZ_Qllt2pE

## Abstract
This project predicts the alcohol content (% vol) of Portuguese "Vinho Verde" white wines from their physicochemical and sensory measurements, using the UCI Wine Quality dataset (4,898 white wine samples, 11 input attributes). The task was treated as a regression problem and solved with the PyCaret library. The data was split into 70% training and 30% hold-out test sets. Features were z-score normalized, the target was Yeo-Johnson transformed, and 19 regression algorithms were compared with 10-fold cross-validation. The best models were then tuned, ensembled (bagging, boosting), blended and stacked. The best model was a Stacking Regressor that combines CatBoost, LightGBM and Extra Trees with a Linear Regression meta-model. On the unseen test set it achieved R² = 0.942, RMSE = 0.296, MAE = 0.213 and MAPE = 2.0%. For comparison, the Linear Regression benchmark scored R² = 0.909, and simply predicting the mean gives an MAE of about 1.03. Feature importance and SHAP analysis showed that density and residual sugar are by far the strongest predictors of alcohol, which is consistent with the physics of wine: ethanol is less dense than water, while sugar increases density.

## Dataset
[Wine Quality Data Set](https://archive.ics.uci.edu/dataset/186/wine+quality) from the UCI Machine Learning Repository (Cortez et al., 2009), white wine data only (`winequality-white.csv`). The notebook downloads it automatically.

| | |
|---|---|
| Samples | 4,898 white wines |
| Target | `alcohol` (numerical, 8.0 – 14.2 % vol) |
| Features | 11, all numerical |
| Missing values | none |

**Features used:** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, quality. No columns were dropped (the dataset has no ID column).

## Method
All steps follow the PyCaret [regression tutorial](https://github.com/pycaret/pycaret/blob/main/notebooks/02_regression.ipynb):

1. **Setup:** 70/30 train/test split, 10-fold cross-validation, z-score normalization, Yeo-Johnson target transform
2. **Compare models:** 19 regression algorithms ranked by R²
3. **Create models:** Linear Regression (benchmark) and LightGBM
4. **Tune model:** random search over a custom LightGBM grid
5. **Ensemble:** bagging and boosting a decision tree
6. **Blend** and 7. **stack** the top 3 models
8. **AutoML:** pick the best model by CV R²
9. **Analyze:** residuals, prediction error, feature importance, learning curve
10. **Evaluate** (interactive) and 11. **interpret** with SHAP
12. **Test** every model on the 30% hold-out set
13. **Finalize**, save and load the pipeline
14. **Predict** the alcohol of a new wine

## Results

**Hold-out test set (30%, never seen during training):**

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **Stacking (CatBoost + LightGBM + Extra Trees)** | **0.2127** | **0.2961** | **0.9424** |
| Tuned LightGBM | 0.2042 | 0.2985 | 0.9415 |
| Blending (top 3) | 0.2174 | 0.3089 | 0.9374 |
| LightGBM | 0.2374 | 0.3215 | 0.9322 |
| Linear Regression | 0.2865 | 0.3718 | 0.9093 |
| Boosted Decision Tree | 0.2276 | 0.3733 | 0.9085 |
| Bagged Decision Tree | 0.2721 | 0.3867 | 0.9019 |

**Top models in `compare_models` (10-fold CV R²):** CatBoost 0.933, LightGBM 0.924, Extra Trees 0.914, Random Forest 0.913 … Linear Regression 0.880.

## Observations
1. Every tree-based model beat the linear regression benchmark. The relationship between the features and alcohol isn't purely linear, and trees can pick up curves and interactions.
2. A single decision tree was the weakest model (CV R² 0.831) because it overfits. Bagging and boosting it brought it up to about 0.905.
3. Tuning LightGBM (learning rate 0.05, 800 trees) improved it from 0.924 to 0.934 CV R², and it had the lowest test MAE of all models.
4. Blending and stacking gave only a small improvement, because the top models were already very close to each other (~0.93).
5. **Density** is by far the most important feature (correlation −0.78), since alcohol is lighter than water. **Residual sugar** is second: sugar makes wine denser, so for the same density more sugar means more alcohol.
6. The final model is off by about 0.21% alcohol on average, versus about 1.03% for always guessing the mean.

## Python version quirks (read before running)
PyCaret's latest stable release (3.3.2) is picky about versions. These are the issues I ran into:

| Issue | What happens | Fix |
|---|---|---|
| **Python 3.12+** | `import pycaret` raises `RuntimeError: Pycaret only supports python 3.9, 3.10, 3.11` | Use Python 3.11 locally. On Colab, use a Python 3.12 runtime and the patch in the first cell (see below) |
| **Python 3.13** (newest Colab default) | `pip install pycaret` tries to compile numpy 1.26 from source, which is slow and fails | Switch the Colab runtime to Python 3.12 |
| **IPython 9** | Plots crash with `ImportError: cannot import name 'backend2gui'`, because PyCaret pins matplotlib < 3.8, which doesn't work with IPython 9 | `pip install "ipython<9"` (Colab already ships an older IPython) |
| **`pip install pycaret[full]`** | Fails on some machines (it pins an old CatBoost with no build available) | Install `pycaret` plus `catboost` separately, as below |
| **macOS: LightGBM / XGBoost** | `Library not loaded: libomp.dylib` | `brew install libomp` |
| **macOS: tuning hangs** | `tune_model` freezes at 0% CPU (parallel workers + OpenMP deadlock) | The notebook already sets `n_jobs=1` in `setup()` |
| **Colab: red `ERROR` after the install cell** | `pip's dependency resolver ... google-colab requires pandas==2.2.2, but you have pandas 2.1.4 ...` and many `WARNING: Ignoring invalid distribution ~andas` lines | **Safe to ignore.** PyCaret needs older pandas, numpy, scipy and scikit-learn, and pip is just warning that other preinstalled Colab packages (plotnine, xarray, umap…) want newer ones. This notebook doesn't use them |
| **`evaluate_model`** | Shows nothing on GitHub / in the saved file | It's an interactive widget, so it only appears while the notebook is running |
| **`evaluate_model`: `TypeError: Plot not supported for this estimator`** | Appears when clicking **Validation Curve**, **Feature Importance** or **Decision Tree** in the widget | **Expected.** The best model is a stacking ensemble, which has no single hyperparameter, feature importances or tree to plot. Click another tab (Residuals, Prediction Error, Cooks Distance, Learning Curve…). Feature importance for the tuned LightGBM is shown separately in step 9 |

A full run of the notebook takes about **10–15 minutes**.

## How to run

### Option 1: Google Colab
1. Click the **Open in Colab** badge at the top of this page.
2. **Runtime → Change runtime type → Runtime version:** pick a version that uses **Python 3.12**, then save. Connecting can take a couple of minutes.
3. Run the first code cell. It installs PyCaret and removes its hard Python-version check, so it imports on 3.12.
4. **Runtime → Restart session.**
5. Run the rest of the notebook from the next cell down (**Runtime → Run cell and below**).

The dataset is downloaded automatically, so there's nothing to upload.

### Option 2: Locally in Visual Studio Code
**Requires Python 3.9 – 3.11** (3.11 recommended). Check with `python3 --version`.

1. Install [Python 3.11](https://www.python.org/downloads/release/python-3119/) if you don't have it. On macOS with Homebrew: `brew install python@3.11 libomp`.
2. In VS Code, install the **Python** and **Jupyter** extensions.
3. Open this folder in VS Code, open a terminal (**Terminal → New Terminal**) and create a virtual environment:

   **macOS / Linux**
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   pip install pycaret catboost "shap==0.44.1" "ipython<9" ipykernel
   ```

   **Windows**
   ```bash
   py -3.11 -m venv venv
   venv\Scripts\activate
   pip install pycaret catboost "shap==0.44.1" "ipython<9" ipykernel
   ```
4. Open `white_wine_alcohol_regression.ipynb`, click **Select Kernel** (top right) → **Python Environments** → choose `venv`.
5. **Skip the first code cell** (it's only for Colab), then run the remaining cells.

You can also use plain Jupyter instead of VS Code: `pip install jupyter`, then `jupyter notebook white_wine_alcohol_regression.ipynb`.

## Files
| File | Description |
|---|---|
| `white_wine_alcohol_regression.ipynb` | The full notebook, with all outputs |
| `LICENSE` | MIT License |

## References
- P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547–553, 2009.
- [PyCaret documentation](https://pycaret.gitbook.io/docs)

## License
[MIT](LICENSE) © 2026 Mykyta Varnikov
