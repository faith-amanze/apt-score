"""
Feature definitions — SAME for every country.
If you cannot explain a feature in one sentence to a trader, drop it.
"""
# Features used for inclusion model (Findex / survey data)
INCLUSION_FEATURES = [
    "age", "female", "rural", "education_level",
    "has_mobile_phone", "has_mobile_money",
    "has_bank_account",  # NOTE: drop this when it is the target
    "saves_formal", "uses_digital_payments",
]

# Features used for repayment model (pilot / real trader data)
REPAYMENT_FEATURES = [
    # money flow
    "avg_monthly_inflow",
    "inflow_stability",  # std / mean, lower = steadier
    "num_transactions_90d",
    "days_with_no_income_last_30d",
    # behaviour
    "airtime_topups_per_month",
    "bill_payments_on_time_rate",
    "savings_rate",
    # business
    "years_in_business",
    "daily_sales_avg",
    "has_fixed_shop",
    # demographics (for fairness check, use carefully)
    "age", "female", "rural",
]

def add_derived_features(df):
    """Create derived features from raw pilot data. Safe to run twice."""
    import pandas as pd
    import numpy as np
    df = df.copy()
    if "monthly_inflow_std" in df.columns and "avg_monthly_inflow" in df.columns:
        df["inflow_stability"] = df["monthly_inflow_std"] / df["avg_monthly_inflow"].replace(0, np.nan)
    if "savings_month_end" in df.columns and "avg_monthly_inflow" in df.columns:
        df["savings_rate"] = df["savings_month_end"] / df["avg_monthly_inflow"].replace(0, np.nan)
    return df.fillna(0)
