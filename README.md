# EV Charging Demand Prediction and Usage Pattern Analysis

A machine-learning project for exploring electric-vehicle charging sessions, predicting charging demand, and analyzing usage patterns. It includes Jupyter notebooks for the data and modeling workflow and a Streamlit dashboard for interactive analysis.

## Features

- Cleans and explores charging-session data.
- Engineers time, session-history, and location features.
- Trains regression models to predict charging demand and classification models for demand categories.
- Explains model behavior with SHAP visualizations.
- Provides a dashboard with demand KPIs, time and location analyses, model comparisons, and predictions.

## Project structure

```text
.
+-- data/
|   +-- raw/                         # Original charging records
|   +-- cleaned/                     # Processed data used by the dashboard
+-- models/
|   +-- classification/              # Classification model and feature list
|   +-- regression/                  # Regression model and feature list
+-- notebooks/                       # Data preparation, EDA, modeling, and explainability
+-- results/shap/                    # Saved model-explanation visualizations
+-- streamlit/                       # Dashboard application and analysis helpers
```

## Getting started

Use Python 3.11 or a compatible Python version. From the project root, create and activate a virtual environment, then install the packages used by the dashboard and notebooks:

```bash
python -m venv .venv
```

On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install streamlit pandas numpy joblib plotly shap matplotlib seaborn scikit-learn xgboost lightgbm jupyter
```

The dashboard expects the cleaned dataset and trained model artifacts at the paths shown in the project structure. Launch it from the project root:

```bash
streamlit run streamlit/app.py
```

To explore or rerun the analysis, start Jupyter from the project root and open the notebooks in `notebooks/` in numbered order:

```bash
jupyter notebook
```

## Data and model artifacts

The repository includes raw and cleaned CSV data, along with trained model and feature-column pickle files required by the dashboard. The source records contain a `UserID` field. Review the dataset's licensing and privacy requirements before redistributing it.

Only load the included pickle model files from a source you trust; Python pickle files can execute code when loaded.

## Notes

- The notebooks may save or load generated models and visualizations as part of their workflow.
- The dashboard expects to be started from the project root so its relative project paths resolve correctly.
