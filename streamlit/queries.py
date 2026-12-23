
import pandas as pd


# ==========================================
# DECODE ONE-HOT ENCODED COLUMNS
# ==========================================

def decode_location(df):

    df = df.copy()

    location_columns = [
        col for col in df.columns
        if col.startswith("Location_")
    ]

    if location_columns:
        df["Location"] = (
            df[location_columns]
            .idxmax(axis=1)
            .str.replace("Location_", "", regex=False)
            .str.title()
        )

    return df


def decode_time_of_day(df):

    df = df.copy()

    time_columns = [
        col for col in df.columns
        if col.startswith("TimeOfDay_")
    ]

    if time_columns:
        df["TimeOfDay"] = (
            df[time_columns]
            .idxmax(axis=1)
            .str.replace("TimeOfDay_", "", regex=False)
        )

    return df


# ==========================================
# PREPARE DASHBOARD DATA
# ==========================================

def prepare_dashboard_data(df):

    df = decode_location(df)
    df = decode_time_of_day(df)

    return df


# ==========================================
# FILTER DATA
# ==========================================

def apply_filters(
    df,
    locations=None,
    charger_types=None,
    companies=None,
    months=None
):

    filtered_df = df.copy()

    if locations:
        filtered_df = filtered_df[
            filtered_df["Location"].isin(locations)
        ]

    if charger_types:
        filtered_df = filtered_df[
            filtered_df["ChargerType"].isin(charger_types)
        ]

    if companies:
        filtered_df = filtered_df[
            filtered_df["ChargerCompany"].isin(companies)
        ]

    if months:
        filtered_df = filtered_df[
            filtered_df["Month"].isin(months)
        ]

    return filtered_df


# ==========================================
# OVERALL KPIs
# ==========================================

def calculate_kpis(df):

    return {
        "Total Sessions": len(df),

        "Total Energy Demand (kWh)": df["Demand"].sum(),

        "Average Demand (kWh)": df["Demand"].mean(),

        "Average Duration": df["Duration"].mean(),

        "Average Charging Power": df["ChargingPower"].mean(),

        "Unique Chargers": df["ChargerID"].nunique()
    }


# ==========================================
# LOCATION-WISE DEMAND
# ==========================================

def location_demand(df):

    return (
        df.groupby("Location")
        .agg(
            Total_Sessions=("Demand", "count"),
            Total_Demand=("Demand", "sum"),
            Average_Demand=("Demand", "mean")
        )
        .reset_index()
        .sort_values("Total_Demand", ascending=False)
    )


# ==========================================
# CHARGER TYPE ANALYSIS
# ==========================================

def charger_type_demand(df):

    return (
        df.groupby("ChargerType")
        .agg(
            Total_Sessions=("Demand", "count"),
            Total_Demand=("Demand", "sum"),
            Average_Demand=("Demand", "mean")
        )
        .reset_index()
        .sort_values("Total_Demand", ascending=False)
    )


# ==========================================
# COMPANY-WISE DEMAND
# ==========================================

def company_demand(df):

    return (
        df.groupby("ChargerCompany")
        .agg(
            Total_Sessions=("Demand", "count"),
            Total_Demand=("Demand", "sum"),
            Average_Demand=("Demand", "mean")
        )
        .reset_index()
        .sort_values("Total_Demand", ascending=False)
    )


# ==========================================
# HOURLY DEMAND
# ==========================================

def hourly_demand(df):

    return (
        df.groupby("Hour")
        .agg(
            Total_Sessions=("Demand", "count"),
            Average_Demand=("Demand", "mean"),
            Total_Demand=("Demand", "sum")
        )
        .reset_index()
        .sort_values("Hour")
    )


# ==========================================
# DAILY DEMAND
# ==========================================

def daily_demand(df):

    return (
        df.groupby("DayOfWeek")
        .agg(
            Total_Sessions=("Demand", "count"),
            Average_Demand=("Demand", "mean"),
            Total_Demand=("Demand", "sum")
        )
        .reset_index()
        .sort_values("DayOfWeek")
    )


# ==========================================
# MONTHLY DEMAND
# ==========================================

def monthly_demand(df):

    return (
        df.groupby("Month")
        .agg(
            Total_Sessions=("Demand", "count"),
            Average_Demand=("Demand", "mean"),
            Total_Demand=("Demand", "sum")
        )
        .reset_index()
        .sort_values("Month")
    )


# ==========================================
# TIME OF DAY DEMAND
# ==========================================

def time_of_day_demand(df):

    return (
        df.groupby("TimeOfDay")
        .agg(
            Total_Sessions=("Demand", "count"),
            Average_Demand=("Demand", "mean"),
            Total_Demand=("Demand", "sum")
        )
        .reset_index()
    )
