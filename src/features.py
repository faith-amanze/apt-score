"""
Feature definitions — NIGERIA v1, Findex 2025
Column names taken from the real CSV: Findex_Microdata_2025_updateNigeria.csv
"""

# For Target v1: account (has any account)
# DO NOT use account_fin / account_mob as features — they ARE the target.
# That would be cheating (leakage).
INCLUSION_FEATURES = [
    "female",
    "age",
    "educ",
    "inc_q",
    "emp_in",
    "urbanicity",
    "saved",
    "borrowed",
    "anydigpayment",
    "internet_use",
    "receive_wages",
    "receive_transfers",
]

# For Target v2: repaid_on_time (pilot data, 200 traders)
REPAYMENT_FEATURES = [
    "avg_monthly_inflow",
    "inflow_stability",
    "num_transactions_90d",
    "days_with_no_income_last_30d",
    "airtime_topups_per_month",
    "bill_payments_on_time_rate",
    "savings_rate",
    "years_in_business",
    "daily_sales_avg",
    "has_fixed_shop",
    "age", "female", "rural",
]

def add_derived_features(df):
    import numpy as np
    df = df.copy()
    # urbanicity in Findex: make a clean rural flag for fairness check
    # If urbanicity == 1 means rural in your file, this works. Check value_counts if unsure.
    if "urbanicity" in df.columns:
        # Most Findex files: 1 = rural, 2 = urban. We keep both forms.
        df["rural"] = (df["urbanicity"] == 1).astype(int)
    if "monthly_inflow_std" in df.columns and "avg_monthly_inflow" in df.columns:
        df["inflow_stability"] = df["monthly_inflow_std"] / df["avg_monthly_inflow"].replace(0, np.nan)
    if "savings_month_end" in df.columns and "avg_monthly_inflow" in df.columns:
        df["savings_rate"] = df["savings_month_end"] / df["avg_monthly_inflow"].replace(0, np.nan)
    return df.fillna(0)
