

import os
import joblib
import pandas as pd
import streamlit as st


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "cleaned",
    "ChargingRecords_Cleaned.csv"
)


MODEL_DIR = os.path.join(BASE_DIR, "models")

REGRESSION_MODEL_PATH = os.path.join(
    MODEL_DIR, "regression",
    "best_regression_model.pkl"
)

REGRESSION_FEATURE_PATH = os.path.join(
    MODEL_DIR, "regression",
    "regression_feature_columns.pkl"
)

CLASSIFICATION_MODEL_PATH = os.path.join(
    MODEL_DIR, "classification",
    "best_classification_model.pkl"
)

CLASSIFICATION_FEATURE_PATH = os.path.join(
    MODEL_DIR, "classification",
    "classification_feature_columns.pkl"
)



# ==========================================
# LOAD CLEANED DATA
# ==========================================

@st.cache_data
def load_data():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


# ==========================================
# LOAD REGRESSION MODEL
# ==========================================

@st.cache_resource
def load_regression_model():

    if not os.path.exists(REGRESSION_MODEL_PATH):
        raise FileNotFoundError(
            "Regression model file not found."
        )

    return joblib.load(REGRESSION_MODEL_PATH)


@st.cache_data
def load_regression_features():

    if not os.path.exists(REGRESSION_FEATURE_PATH):
        raise FileNotFoundError(
            "Regression feature columns file not found."
        )

    return joblib.load(REGRESSION_FEATURE_PATH)


# ==========================================
# LOAD CLASSIFICATION MODEL
# ==========================================

@st.cache_resource
def load_classification_model():

    if not os.path.exists(CLASSIFICATION_MODEL_PATH):
        raise FileNotFoundError(
            "Classification model file not found."
        )

    return joblib.load(CLASSIFICATION_MODEL_PATH)


@st.cache_data
def load_classification_features():

    if not os.path.exists(CLASSIFICATION_FEATURE_PATH):
        raise FileNotFoundError(
            "Classification feature columns file not found."
        )

    return joblib.load(CLASSIFICATION_FEATURE_PATH)


