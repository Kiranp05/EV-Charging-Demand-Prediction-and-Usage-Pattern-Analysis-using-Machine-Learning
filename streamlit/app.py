
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import shap
import matplotlib.pyplot as plt

from database import (
    load_data,
    load_regression_model,
    load_regression_features
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EV Charging Demand Dashboard",
    page_icon="⚡",
    layout="wide"
)


# ==================================================
# 2. PROJECT PATHS
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

CLASSIFICATION_DIR = os.path.join(
    BASE_DIR, "models", "classification"
)


# ==================================================
# 3. CLASSIFICATION MODEL LOADING
# ==================================================

@st.cache_resource
def load_classification_model():

    model_path = os.path.join(
        CLASSIFICATION_DIR,
        "best_classification_model.pkl"
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    return joblib.load(model_path)


@st.cache_resource
def load_classification_features():

    features_path = os.path.join(
        CLASSIFICATION_DIR,
        "classification_feature_columns.pkl"
    )

    if not os.path.exists(features_path):
        raise FileNotFoundError(features_path)

    return joblib.load(features_path)


# ==================================================
# 4. LOAD CLEANED DATA
# ==================================================

try:

    df = load_data()

    numeric_columns = [
        "ChargerID",
        "ChargerCompany",
        "ChargerType",
        "Duration",
        "Demand",
        "Hour",
        "Day",
        "Month",
        "DayOfWeek",
        "IsWeekend",
        "ChargingPower",
        "PreviousSessionCount",
        "PreviousAverageDemand",
        "PreviousAverageDuration",
        "PreviousLocationSessionCount",
        "PreviousLocationAverageDemand"
    ]

    for col in numeric_columns:

        if col in df.columns:
            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

    # Reconstruct StartDateTime
    df["StartDateTime"] = pd.to_datetime(
        df["StartDay"].astype(str).str.strip()
        + " "
        + df["StartTime"].astype(str).str.strip(),
        errors="coerce",
        dayfirst=True
    )

    # Reconstruct EndDateTime
    df["EndDateTime"] = pd.to_datetime(
        df["EndDay"].astype(str).str.strip()
        + " "
        + df["EndTime"].astype(str).str.strip(),
        errors="coerce",
        dayfirst=True
    )

    df["Year"] = df["StartDateTime"].dt.year

    # Reconstruct Location
    location_columns = [
        col for col in df.columns
        if col.startswith("Location_")
    ]

    if not location_columns:
        st.error("Location one-hot encoded columns not found.")
        st.stop()

    df["Location"] = (
        df[location_columns]
        .idxmax(axis=1)
        .str.replace("Location_", "", regex=False)
        .str.title()
    )

    # Reconstruct TimeOfDay
    time_columns = [
        col for col in df.columns
        if col.startswith("TimeOfDay_")
    ]

    if not time_columns:
        st.error("TimeOfDay one-hot encoded columns not found.")
        st.stop()

    df["TimeOfDay"] = (
        df[time_columns]
        .idxmax(axis=1)
        .str.replace("TimeOfDay_", "", regex=False)
    )

except FileNotFoundError as e:

    st.error(f"Dataset or artifact not found: {e}")
    st.stop()

except Exception as e:

    st.error(f"Data loading error: {e}")
    st.stop()


# ==================================================
# 5. DASHBOARD HEADER
# ==================================================

st.title("⚡ EV Charging Demand Prediction")

st.subheader(
    "Electric Vehicle Charging Analytics Dashboard"
)

st.caption(
    "Analyze charging demand, temporal patterns, "
    "locations and charger performance."
)


# ==================================================
# 6. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Overview",
        "Demand Analysis",
        "Location Analysis",
        "Charger Analysis",
        "Regression Model",
        "Classification Model",
        "Model Performance",
        "Feature Importance",
        "Explainability"
    ]
)


# ==================================================
# 7. SIDEBAR FILTERS
# ==================================================

st.sidebar.divider()
st.sidebar.header("Dashboard Filters")

available_years = sorted(
    df["Year"].dropna().astype(int).unique().tolist()
)

selected_years = st.sidebar.multiselect(
    "Select Year",
    available_years,
    default=available_years
)

valid_dates = df["StartDateTime"].dropna()

if not valid_dates.empty:

    min_date = valid_dates.min().date()
    max_date = valid_dates.max().date()

    selected_date_range = st.sidebar.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

else:

    selected_date_range = None

    st.sidebar.warning(
        "StartDay and StartTime could not be parsed."
    )

available_months = sorted(
    df["Month"].dropna().astype(int).unique().tolist()
)

selected_months = st.sidebar.multiselect(
    "Select Month",
    available_months,
    default=available_months
)

available_days = sorted(
    df["DayOfWeek"].dropna().astype(int).unique().tolist()
)

selected_days = st.sidebar.multiselect(
    "Select Day of Week",
    available_days,
    default=available_days
)

hour_values = df["Hour"].dropna()

if not hour_values.empty:

    min_hour = int(hour_values.min())
    max_hour = int(hour_values.max())

    selected_hours = st.sidebar.slider(
        "Select Hour Range",
        min_value=min_hour,
        max_value=max_hour,
        value=(min_hour, max_hour)
    )

else:

    selected_hours = (0, 23)

available_times = sorted(
    df["TimeOfDay"].dropna().unique().tolist()
)

selected_times = st.sidebar.multiselect(
    "Select Time of Day",
    available_times,
    default=available_times
)

available_locations = sorted(
    df["Location"].dropna().unique().tolist()
)

selected_locations = st.sidebar.multiselect(
    "Select Location",
    available_locations,
    default=available_locations
)

available_charger_types = sorted(
    df["ChargerType"].dropna().unique().tolist()
)

selected_charger_types = st.sidebar.multiselect(
    "Select Charger Type",
    available_charger_types,
    default=available_charger_types
)


# ==================================================
# 8. APPLY FILTERS
# ==================================================

filtered_df = df.copy()

filtered_df = filtered_df[
    filtered_df["Year"].isin(selected_years)
]

if (
    selected_date_range is not None
    and len(selected_date_range) == 2
):

    start_date, end_date = selected_date_range

    filtered_df = filtered_df[
        filtered_df["StartDateTime"].dt.date.between(
            start_date,
            end_date
        )
    ]

filtered_df = filtered_df[
    (filtered_df["Month"].isin(selected_months)) &
    (filtered_df["DayOfWeek"].isin(selected_days)) &
    (filtered_df["Hour"].between(
        selected_hours[0],
        selected_hours[1]
    )) &
    (filtered_df["TimeOfDay"].isin(selected_times)) &
    (filtered_df["Location"].isin(selected_locations)) &
    (filtered_df["ChargerType"].isin(selected_charger_types))
].copy()


# ==================================================
# 9. KPI FUNCTION
# ==================================================

def display_kpis(data):

    total_sessions = len(data)
    total_demand = data["Demand"].sum()
    average_demand = data["Demand"].mean()
    average_duration = data["Duration"].mean()
    average_power = data["ChargingPower"].mean()
    unique_chargers = data["ChargerID"].nunique()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Charging Sessions",
        f"{total_sessions:,}"
    )

    col2.metric(
        "Total Energy Demand",
        f"{total_demand:,.2f} kWh"
    )

    col3.metric(
        "Average Demand",
        f"{average_demand:.2f} kWh"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Average Duration",
        f"{average_duration:.2f} min"
    )

    col5.metric(
        "Average Charging Power",
        f"{average_power:.2f} kW"
    )

    col6.metric(
        "Unique Chargers",
        f"{unique_chargers:,}"
    )


# ==================================================
# 10. CHECK FILTERED DATA
# ==================================================

if (
    page in [
        "Overview",
        "Demand Analysis",
        "Location Analysis",
        "Charger Analysis"
    ]
    and filtered_df.empty
):

    st.warning(
        "No records found for the selected filters. "
        "Please modify your filter selections."
    )

    st.stop()


# ==================================================
# 11. OVERVIEW
# ==================================================

if page == "Overview":

    st.header("Dashboard Overview")

    display_kpis(filtered_df)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Demand Distribution")

        fig = px.histogram(
            filtered_df,
            x="Demand",
            nbins=40,
            title="Distribution of Charging Demand",
            labels={"Demand": "Energy Demand (kWh)"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        st.subheader("Monthly Demand Trend")

        monthly = (
            filtered_df
            .set_index("StartDateTime")
            .resample("ME")["Demand"]
            .sum()
            .reset_index()
        )

        fig = px.line(
            monthly,
            x="StartDateTime",
            y="Demand",
            markers=True,
            title="Monthly Energy Demand"
        )

        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:

        hourly = (
            filtered_df
            .groupby("Hour", as_index=False)
            .agg(Average_Demand=("Demand", "mean"))
            .sort_values("Hour")
        )

        fig = px.line(
            hourly,
            x="Hour",
            y="Average_Demand",
            markers=True,
            title="Hourly Demand Pattern"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col4:

        time_analysis = (
            filtered_df
            .groupby("TimeOfDay", as_index=False)
            .agg(Total_Demand=("Demand", "sum"))
        )

        fig = px.pie(
            time_analysis,
            names="TimeOfDay",
            values="Total_Demand",
            hole=0.4,
            title="Demand by Time of Day"
        )

        st.plotly_chart(fig, use_container_width=True)


# ==================================================
# 12. DEMAND ANALYSIS
# ==================================================

elif page == "Demand Analysis":

    st.header("Charging Demand Analysis")

    display_kpis(filtered_df)

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        hourly = (
            filtered_df
            .groupby("Hour", as_index=False)
            .agg(Average_Demand=("Demand", "mean"))
            .sort_values("Hour")
        )

        fig = px.line(
            hourly,
            x="Hour",
            y="Average_Demand",
            markers=True,
            title="Average Demand by Hour"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        weekday = (
            filtered_df
            .groupby("DayOfWeek", as_index=False)
            .agg(Average_Demand=("Demand", "mean"))
            .sort_values("DayOfWeek")
        )

        fig = px.bar(
            weekday,
            x="DayOfWeek",
            y="Average_Demand",
            title="Average Demand by Day of Week"
        )

        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:

        weekend = (
            filtered_df
            .groupby("IsWeekend", as_index=False)
            .agg(Average_Demand=("Demand", "mean"))
        )

        weekend["Day_Type"] = weekend["IsWeekend"].map({
            0: "Weekday",
            1: "Weekend"
        })

        fig = px.bar(
            weekend,
            x="Day_Type",
            y="Average_Demand",
            title="Weekday vs Weekend Demand"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col4:

        fig = px.scatter(
            filtered_df,
            x="Duration",
            y="Demand",
            color="ChargerType",
            opacity=0.6,
            title="Duration vs Energy Demand"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    monthly = (
        filtered_df
        .set_index("StartDateTime")
        .resample("ME")["Demand"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        monthly,
        x="StartDateTime",
        y="Demand",
        markers=True,
        title="Monthly Total Energy Demand"
    )

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# 13. LOCATION ANALYSIS
# ==================================================

elif page == "Location Analysis":

    st.header("Location-wise Charging Analysis")

    display_kpis(filtered_df)

    location_analysis = (
        filtered_df
        .groupby("Location", as_index=False)
        .agg(
            Total_Sessions=("ChargerID", "count"),
            Total_Demand=("Demand", "sum"),
            Average_Demand=("Demand", "mean"),
            Average_Duration=("Duration", "mean")
        )
        .sort_values("Total_Demand", ascending=False)
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            location_analysis,
            x="Location",
            y="Total_Demand",
            title="Total Demand by Location"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.pie(
            location_analysis,
            names="Location",
            values="Total_Sessions",
            hole=0.4,
            title="Sessions by Location"
        )

        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:

        fig = px.bar(
            location_analysis.sort_values(
                "Average_Demand",
                ascending=False
            ),
            x="Location",
            y="Average_Demand",
            title="Average Demand by Location"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col4:

        fig = px.bar(
            location_analysis.sort_values(
                "Average_Duration",
                ascending=False
            ),
            x="Location",
            y="Average_Duration",
            title="Average Duration by Location"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Location Performance Summary")

    st.dataframe(
        location_analysis.round(2),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 14. CHARGER ANALYSIS
# ==================================================

elif page == "Charger Analysis":

    st.header("Charger Performance Analysis")

    display_kpis(filtered_df)

    charger_analysis = (
        filtered_df
        .groupby("ChargerType", as_index=False)
        .agg(
            Total_Sessions=("ChargerID", "count"),
            Total_Demand=("Demand", "sum"),
            Average_Demand=("Demand", "mean"),
            Average_Duration=("Duration", "mean"),
            Average_Power=("ChargingPower", "mean"),
            Unique_Chargers=("ChargerID", "nunique")
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            charger_analysis,
            x="ChargerType",
            y="Total_Demand",
            title="Total Demand by Charger Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.pie(
            charger_analysis,
            names="ChargerType",
            values="Total_Sessions",
            hole=0.4,
            title="Sessions by Charger Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:

        fig = px.bar(
            charger_analysis,
            x="ChargerType",
            y="Average_Demand",
            title="Average Demand by Charger Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col4:

        fig = px.bar(
            charger_analysis,
            x="ChargerType",
            y="Average_Power",
            title="Average Charging Power by Charger Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Charger Company Analysis")

    company_analysis = (
        filtered_df
        .groupby("ChargerCompany", as_index=False)
        .agg(
            Total_Sessions=("ChargerID", "count"),
            Total_Demand=("Demand", "sum"),
            Average_Demand=("Demand", "mean"),
            Unique_Chargers=("ChargerID", "nunique")
        )
        .sort_values("Total_Demand", ascending=False)
    )

    fig = px.bar(
        company_analysis.head(15),
        x="ChargerCompany",
        y="Total_Demand",
        title="Top 15 Charger Companies by Demand"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Charger Performance Summary")

    st.dataframe(
        charger_analysis.round(2),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# 15. REGRESSION MODEL PAGE
# ==================================================

elif page == "Regression Model":

    st.header("Regression Model – Demand Prediction")

    st.write(
        "Predict EV charging energy demand using "
        "the trained and hyperparameter-tuned LightGBM model."
    )

    try:

        model = load_regression_model()
        feature_columns = load_regression_features()

        missing_features = [
            col for col in feature_columns
            if col not in df.columns
        ]

        if missing_features:

            st.error(
                f"Missing regression features: {missing_features}"
            )

            st.stop()

        if "Demand" in feature_columns:

            st.error(
                "Target leakage detected: Demand is included "
                "in regression features."
            )

            st.stop()

        st.subheader("Select Charging Session")

        selected_index = st.selectbox(
            "Choose a dataset record:",
            options=df.index.tolist(),
            key="regression_session",
            format_func=lambda x: f"Record {x}"
        )

        selected_row = df.loc[[selected_index]]

        input_data = selected_row[
            feature_columns
        ].copy()

        if input_data.isnull().any().any():

            st.error(
                "Selected record contains missing feature values."
            )

            st.stop()

        prediction = model.predict(input_data)[0]

        actual_demand = selected_row["Demand"].iloc[0]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Demand",
            f"{prediction:.2f} kWh"
        )

        col2.metric(
            "Actual Demand",
            f"{actual_demand:.2f} kWh"
        )

        col3.metric(
            "Prediction Error",
            f"{abs(prediction - actual_demand):.2f} kWh"
        )

    except FileNotFoundError as e:

        st.error(f"Regression artifact not found: {e}")

    except Exception as e:

        st.error(f"Regression prediction error: {e}")


# ==================================================
# 16. CLASSIFICATION MODEL PAGE
# ==================================================

elif page == "Classification Model":

    st.header(
        "Classification Model – High-Demand Session Prediction"
    )

    st.write(
        "Predict whether a charging session is high demand "
        "using the Decision Tree model."
    )

    try:

        clf_model = load_classification_model()
        clf_features = load_classification_features()

        st.subheader("Select Charging Session")

        selected_index = st.selectbox(
            "Choose a charging session:",
            options=df.index.tolist(),
            key="classification_session",
            format_func=lambda x: f"Session {x}"
        )

        selected_session = df.loc[[selected_index]].copy()

        selected_session = selected_session.loc[
            :,
            ~selected_session.columns.duplicated()
        ]

        missing_features = [
            col for col in clf_features
            if col not in selected_session.columns
        ]

        if missing_features:

            st.error(
                f"Missing classification features: {missing_features}"
            )

            st.stop()

        input_data = selected_session.reindex(
            columns=clf_features
        )

        if input_data.isnull().any().any():

            st.error(
                "Selected session contains missing feature values."
            )

            st.stop()

        prediction = clf_model.predict(input_data)[0]

        st.divider()

        st.subheader("Classification Prediction")

        if prediction == 1:

            st.markdown("## **High Demand**")

        else:

            st.markdown("## **Low Demand**")

    except FileNotFoundError as e:

        st.error(f"Classification artifact not found: {e}")

    except Exception as e:

        st.error(f"Classification prediction failed: {e}")


# ==================================================
# 17. MODEL PERFORMANCE PAGE
# ==================================================

elif page == "Model Performance":

    st.header("Model Performance Comparison")

    # Regression results

    st.subheader("Regression Model Comparison")

    regression_results = pd.DataFrame({
        "Model": [
            "Tuned LightGBM",
            "LightGBM",
            "Gradient Boosting",
            "XGBoost",
            "Linear Regression",
            "Random Forest",
            "Decision Tree"
        ],
        "MAE": [
            7.358323, 7.364264, 7.440180,
            7.642673, 7.656992, 7.709313, 10.985687
        ],
        "MSE": [
            89.956402, 90.341224, 91.031706,
            97.713056, 94.863732, 96.313797, 205.236510
        ],
        "RMSE": [
            9.484535, 9.504800, 9.541054,
            9.884991, 9.739801, 9.813959, 14.326078
        ],
        "R2 Score": [
            0.207657, 0.204268, 0.198186,
            0.139336, 0.164433, 0.151661, -0.807738
        ]
    })

    st.markdown("### Regression Evaluation Metrics")

    st.dataframe(
        regression_results.style.format({
            "MAE": "{:.4f}",
            "MSE": "{:.4f}",
            "RMSE": "{:.4f}",
            "R2 Score": "{:.4f}"
        }).highlight_max(
            subset=["R2 Score"],
            color="lightgreen"
        ).highlight_min(
            subset=["MAE", "MSE", "RMSE"],
            color="lightgreen"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.success("Best Regression Model: Tuned LightGBM")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            regression_results,
            x="Model",
            y="R2 Score",
            title="Regression Models - R2 Score",
            text_auto=".3f"
        )

        fig.update_layout(xaxis_tickangle=-30)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            regression_results,
            x="Model",
            y="RMSE",
            title="Regression Models - RMSE",
            text_auto=".2f"
        )

        fig.update_layout(xaxis_tickangle=-30)

        st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        regression_results,
        x="Model",
        y="MAE",
        title="Regression Models - MAE",
        text_auto=".2f"
    )

    fig.update_layout(xaxis_tickangle=-30)

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Classification results

    st.subheader("Classification Model Comparison")

    classification_results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "KNN",
            "SVM",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
            "LightGBM"
        ],
        "Accuracy": [
            0.864986, 0.813442, 0.876548, 0.891317,
            0.823586, 0.888035, 0.884231, 0.887737
        ],
        "Precision": [
            0.840480, 0.790472, 0.844130, 0.863475,
            0.802849, 0.861892, 0.854761, 0.851282
        ],
        "Recall": [
            0.894433, 0.843018, 0.917706, 0.924551,
            0.848646, 0.918923, 0.920292, 0.934287
        ],
        "F1 Score": [
            0.866618, 0.815900, 0.879382, 0.892970,
            0.825113, 0.889494, 0.886317, 0.890855
        ]
    })

    st.markdown("### Classification Evaluation Metrics")

    st.dataframe(
        classification_results.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}"
        }).highlight_max(
            subset=[
                "Accuracy", "Precision",
                "Recall", "F1 Score"
            ],
            color="lightgreen"
        ),
        use_container_width=True,
        hide_index=True
    )

    st.success("Best Classification Model: Decision Tree")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            classification_results,
            x="Model",
            y="Accuracy",
            title="Classification Models - Accuracy",
            text_auto=".3f"
        )

        fig.update_layout(xaxis_tickangle=-30)

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        fig = px.bar(
            classification_results,
            x="Model",
            y="F1 Score",
            title="Classification Models - F1 Score",
            text_auto=".3f"
        )

        fig.update_layout(xaxis_tickangle=-30)

        st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        classification_results,
        x="Model",
        y=["Precision", "Recall", "F1 Score"],
        barmode="group",
        title="Classification Models - Precision, Recall and F1"
    )

    fig.update_layout(xaxis_tickangle=-30)

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# 18. FEATURE IMPORTANCE PAGE
# ==================================================

elif page == "Feature Importance":

    st.header("Feature Importance Analysis")

    st.markdown(
        "Identify the most influential features affecting "
        "EV charging demand predictions."
    )

    selected_model = st.selectbox(
        "Select Model",
        [
            "Regression - Tuned LightGBM",
            "Classification - Decision Tree"
        ],
        key="feature_importance_model"
    )

    try:

        if selected_model == "Regression - Tuned LightGBM":

            model = load_regression_model()
            feature_columns = load_regression_features()

            model_name = "Tuned LightGBM"
            model_type = "Regression"

        else:

            model = load_classification_model()
            feature_columns = load_classification_features()

            model_name = "Decision Tree"
            model_type = "Classification"

        if not hasattr(model, "feature_importances_"):

            st.error(
                f"{model_name} does not expose built-in feature importance."
            )

        else:

            importance_values = model.feature_importances_

            if len(feature_columns) != len(importance_values):

                st.error("Feature count mismatch.")

            else:

                importance_df = pd.DataFrame({
                    "Feature": feature_columns,
                    "Importance": importance_values
                })

                importance_df = importance_df.sort_values(
                    "Importance",
                    ascending=False
                ).reset_index(drop=True)

                total_importance = importance_df["Importance"].sum()

                if total_importance > 0:

                    importance_df["Importance (%)"] = (
                        importance_df["Importance"]
                        / total_importance
                    ) * 100

                else:

                    importance_df["Importance (%)"] = 0.0

                st.markdown("### Model Information")

                col1, col2, col3 = st.columns(3)

                col1.metric("Model", model_name)
                col2.metric("Total Features", len(feature_columns))

                col3.metric(
                    "Top Feature",
                    importance_df.iloc[0]["Feature"]
                )

                st.divider()

                st.markdown("### Top 10 Important Features")

                top_features = importance_df.head(10)

                plot_data = top_features.sort_values(
                    "Importance (%)",
                    ascending=True
                )

                fig = px.bar(
                    plot_data,
                    x="Importance (%)",
                    y="Feature",
                    orientation="h",
                    text=plot_data["Importance (%)"].apply(
                        lambda x: f"{x:.2f}%"
                    ),
                    title=f"Top 10 Features - {model_name}"
                )

                fig.update_layout(
                    xaxis_title="Importance (%)",
                    yaxis_title="Feature"
                )

                st.plotly_chart(fig, use_container_width=True)

                st.divider()

                st.markdown(
                    "### Complete Feature Importance Ranking"
                )

                st.dataframe(
                    importance_df.style.format({
                        "Importance": "{:.6f}",
                        "Importance (%)": "{:.2f}%"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                csv = importance_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Feature Importance CSV",
                    data=csv,
                    file_name=(
                        f"{model_type.lower()}_"
                        "feature_importance.csv"
                    ),
                    mime="text/csv"
                )

                if len(importance_df) > 0:

                    top_feature = importance_df.iloc[0]

                    st.info(
                        f"**Key Observation:** "
                        f"{top_feature['Feature']} is the most "
                        f"important feature in the {model_name} model, "
                        f"contributing "
                        f"{top_feature['Importance (%)']:.2f}% "
                        f"of the model's total feature importance."
                    )

    except Exception as e:

        st.error(f"Unable to calculate feature importance: {e}")


# ==================================================
# 19. EXPLAINABILITY PAGE
# ==================================================

elif page == "Explainability":

    st.header("Model Explainability")

    st.markdown(
        "Understand how individual features influence "
        "EV charging demand predictions using SHAP."
    )


    # ==============================================
    # MODEL SELECTION
    # ==============================================

    selected_model = st.selectbox(
        "Select Model",
        [
            "Regression - Tuned LightGBM",
            "Classification - Decision Tree"
        ],
        key="explainability_model"
    )

    try:

        # ==========================================
        # LOAD MODEL AND FEATURE COLUMNS
        # ==========================================

        if selected_model == "Regression - Tuned LightGBM":

            model = load_regression_model()
            feature_columns = load_regression_features()

            model_name = "Tuned LightGBM"
            model_type = "Regression"

        else:

            model = load_classification_model()
            feature_columns = load_classification_features()

            model_name = "Decision Tree"
            model_type = "Classification"

        # ==========================================
        # PREPARE MODEL FEATURES
        # ==========================================

        missing_features = [
            col for col in feature_columns
            if col not in df.columns
        ]

        if missing_features:

            st.error(
                "Required model features are missing "
                "from the dashboard dataset."
            )

            st.write("Missing features:", missing_features)

            st.stop()

        X = df[feature_columns].copy()

        X = X.apply(
            pd.to_numeric,
            errors="coerce"
        )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        X = X.dropna()

        if X.empty:

            st.error(
                "No valid records available for SHAP analysis."
            )

            st.stop()

        # Use the same 2000-row sample size as notebook
        X_sample = X.sample(
            n=min(2000, len(X)),
            random_state=42
        )

        # ==========================================
        # MODEL INFORMATION
        # ==========================================

        st.markdown("### Model Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Model", model_name)

        col2.metric(
            "Total Features",
            len(feature_columns)
        )

        col3.metric(
            "Records Analyzed",
            len(X_sample)
        )

        st.divider()

        # ==========================================
        # INITIALIZE SHAP EXPLAINER
        # ==========================================

        st.markdown("### SHAP Analysis")

        with st.spinner("Generating SHAP explanations..."):

            explainer = shap.TreeExplainer(model)

            raw_shap_values = explainer.shap_values(
                X_sample,
                check_additivity=False
            )

        # ==========================================
        # HANDLE REGRESSION AND CLASSIFICATION
        # ==========================================

        if model_type == "Classification":

            classes = list(model.classes_)

            if 1 not in classes:

                st.error(
                    "Positive class 1 is not available "
                    "in the classification model."
                )

                st.stop()

            positive_class_index = classes.index(1)

            selected_class = st.selectbox(
                "Select Demand Class to Explain",
                classes,
                index=positive_class_index,
                format_func=lambda x: (
                    "High Demand (1)" if x == 1
                    else "Low Demand (0)" if x == 0
                    else str(x)
                ),
                key="shap_class"
            )

            class_index = classes.index(selected_class)

            # Older SHAP versions return a list
            if isinstance(raw_shap_values, list):

                selected_values = raw_shap_values[class_index]

            else:

                values = np.asarray(raw_shap_values)

                # Newer SHAP versions may return:
                # (samples, features, classes)

                if values.ndim == 3:

                    if values.shape[-1] == len(classes):

                        selected_values = values[:, :, class_index]

                    elif values.shape[0] == len(classes):

                        selected_values = values[class_index]

                    else:

                        st.error(
                            f"Unexpected SHAP shape: {values.shape}"
                        )

                        st.stop()

                elif values.ndim == 2:

                    selected_values = values

                else:

                    st.error(
                        f"Unsupported classification SHAP shape: "
                        f"{values.shape}"
                    )

                    st.stop()

            # Select expected value for the chosen class
            expected_value = np.asarray(
                explainer.expected_value
            )

            if expected_value.ndim > 0 and expected_value.size > 1:

                expected_value = expected_value.reshape(-1)[
                    class_index
                ]

            else:

                expected_value = expected_value.reshape(-1)[0]

            class_label = (
                "High Demand" if selected_class == 1
                else "Low Demand" if selected_class == 0
                else str(selected_class)
            )

            st.caption(
                f"Explaining classification output: {class_label}"
            )

        else:

            selected_values = np.asarray(raw_shap_values)

            if selected_values.ndim == 3:

                selected_values = selected_values[:, :, 0]

            expected_value = np.asarray(
                explainer.expected_value
            ).reshape(-1)[0]

        # Verify SHAP dimensions
        if selected_values.shape != (
            len(X_sample),
            len(feature_columns)
        ):

            st.error(
                "SHAP values do not match the input feature dimensions. "
                f"SHAP shape: {selected_values.shape}, "
                f"Expected: {(len(X_sample), len(feature_columns))}"
            )

            st.stop()

        # ==========================================
        # CREATE SHAP EXPLANATION
        # ==========================================

        shap_explanation = shap.Explanation(
            values=selected_values,
            base_values=np.full(
                len(X_sample),
                expected_value
            ),
            data=X_sample.values,
            feature_names=feature_columns
        )

        # ==========================================
        # 1. SHAP FEATURE IMPORTANCE
        # ==========================================

        st.divider()

        st.markdown("### 1. SHAP Feature Importance")

        shap_importance = pd.DataFrame({
            "Feature": feature_columns,
            "Mean Absolute SHAP Value": np.abs(
                selected_values
            ).mean(axis=0)
        })

        shap_importance = shap_importance.sort_values(
            "Mean Absolute SHAP Value",
            ascending=False
        ).reset_index(drop=True)

        st.markdown("#### Top 15 Influential Features")

        fig, ax = plt.subplots(figsize=(10, 7))

        top_features = shap_importance.head(15).iloc[::-1]

        ax.barh(
            top_features["Feature"],
            top_features["Mean Absolute SHAP Value"]
        )

        ax.set_xlabel("Mean Absolute SHAP Value")

        ax.set_title(
            f"SHAP Feature Importance - {model_name}"
        )

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            shap_importance.head(15).style.format({
                "Mean Absolute SHAP Value": "{:.6f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        # Download SHAP importance
        csv = shap_importance.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download SHAP Feature Importance CSV",
            data=csv,
            file_name=f"{model_type.lower()}_shap_importance.csv",
            mime="text/csv"
        )

        st.divider()

        # ==========================================
        # 2. SHAP SUMMARY DOT PLOT
        # ==========================================

        st.markdown("### 2. SHAP Summary Dot Plot")

        st.caption(
            "Shows the distribution, direction and magnitude "
            "of feature contributions."
        )

        shap.summary_plot(
            selected_values,
            X_sample,
            plot_type="dot",
            max_display=15,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(10, 7)

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # ==========================================
        # 3. SHAP SUMMARY BAR PLOT
        # ==========================================

        st.markdown("### 3. SHAP Summary Bar Plot")

        st.caption(
            "Ranks features using their mean absolute SHAP values."
        )

        shap.summary_plot(
            selected_values,
            X_sample,
            plot_type="bar",
            max_display=15,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(10, 7)

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # ==========================================
        # 4. SHAP DEPENDENCE PLOTS
        # ==========================================

        st.markdown("### 4. SHAP Dependence Plots")

        st.caption(
            "Explore how individual feature values influence "
            "the model's predictions."
        )

        dependence_features = (
            shap_importance
            .head(3)["Feature"]
            .tolist()
        )

        selected_dependence_feature = st.selectbox(
            "Select Feature for Dependence Plot",
            dependence_features,
            key="shap_dependence_feature"
        )

        shap.dependence_plot(
            selected_dependence_feature,
            selected_values,
            X_sample,
            interaction_index=None,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(10, 6)

        st.pyplot(fig)
        plt.close(fig)

        st.divider()

        # ==========================================
        # 5. INDIVIDUAL PREDICTION EXPLANATION
        # ==========================================

        st.markdown("### 5. Individual Prediction Explanation")

        st.caption(
            "Select a charging session to understand "
            "why the model produced its prediction."
        )

        selected_index = st.selectbox(
            "Select Charging Session",
            X_sample.index.tolist(),
            key="shap_session",
            format_func=lambda x: f"Session {x}"
        )

        row_position = X_sample.index.get_loc(
            selected_index
        )

        selected_row = X_sample.iloc[[row_position]]

        prediction = model.predict(selected_row)[0]

        if model_type == "Regression":

            st.metric(
                "Predicted Energy Demand",
                f"{prediction:.2f} kWh"
            )

        else:

            prediction_label = (
                "High Demand" if prediction == 1
                else "Low Demand"
            )

            st.metric(
                "Predicted Demand Class",
                prediction_label
            )

        st.divider()

        # ==========================================
        # 6. SHAP WATERFALL PLOT
        # ==========================================

        st.markdown("### 6. SHAP Waterfall Plot")

        st.caption(
            "Explains how individual features contribute "
            "to the selected prediction."
        )

        shap.plots.waterfall(
            shap_explanation[row_position],
            max_display=15,
            show=False
        )

        fig = plt.gcf()

        fig.set_size_inches(10, 7)

        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "Positive SHAP values push the selected model output "
            "higher, while negative SHAP values push it lower. "
            "For classification, the explanation corresponds "
            "to the selected class output."
        )

    except FileNotFoundError as e:

        st.error(
            f"Model or feature artifact not found: {e}"
        )

    except Exception as e:

        st.error(
            f"Unable to generate SHAP explanations: {e}"
        )


# ==================================================
# 20. FOOTER
# ==================================================

st.divider()

st.caption(
    "EV Charging Demand Prediction | "
    "Interactive Analytics Dashboard"
)
