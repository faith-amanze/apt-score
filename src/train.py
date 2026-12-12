"""
Train AptScore for ONE country.

Examples:
  python src/train.py --country nigeria --target account
  python src/train.py --country nigeria --target repaid_on_time --data data/nigeria/pilot_lagos_200.csv

Targets:
  account         -> inclusion model (Findex / survey, proves method in new country)
  repaid_on_time  -> repayment model (pilot data, what lenders pay for)
"""
import argparse, json
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, recall_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.features import INCLUSION_FEATURES, REPAYMENT_FEATURES, add_derived_features

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", required=True, help="e.g. nigeria, ghana")
    ap.add_argument("--target", default="account", choices=["account", "repaid_on_time"])
    ap.add_argument("--data", default=None, help="CSV path. Defaults to data/<country>/findex_2025_<country>.csv")
    args = ap.parse_args()

    data_path = args.data or f"data/{args.country}/findex_2025_{args.country}.csv"
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} rows from {data_path}")
    print(f"Columns: {list(df.columns)}")
    df = add_derived_features(df)

    if args.target == "account":
        # Map common Findex column names to our names — adjust after you inspect CSV
        rename = {
            "account": "account", "account_t_d": "account",
            "female": "female", "age": "age",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
        features = [f for f in INCLUSION_FEATURES if f in df.columns and f != "account"]
    else:
        features = [f for f in REPAYMENT_FEATURES if f in df.columns]

    print(f"Features used ({len(features)}): {features}")
    X = df[features].fillna(0)
    y = df[args.target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Primary model: explainable logistic regression
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    print(f"\nLogistic Regression ROC-AUC: {roc_auc_score(y_test, prob):.3f}")
    print(f"Recall (finds good borrowers): {recall_score(y_test, prob > 0.5):.3f}")
    print(classification_report(y_test, prob > 0.5))

    # Baseline check: random forest, for comparison only
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print(f"Random Forest ROC-AUC (comparison): {roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]):.3f}")

    # Fairness check — do NOT skip this
    if "female" in df.columns:
        for label, mask in [("female", X_test["female"] == 1), ("male", X_test["female"] == 0)]:
            if mask.sum() > 20:
                print(f"Fairness {label}: ROC-AUC {roc_auc_score(y_test[mask], prob[mask]):.3f} (n={mask.sum()})")
    if "rural" in df.columns:
        for label, mask in [("rural", X_test["rural"] == 1), ("urban", X_test["rural"] == 0)]:
            if mask.sum() > 20:
                print(f"Fairness {label}: ROC-AUC {roc_auc_score(y_test[mask], prob[mask]):.3f} (n={mask.sum()})")

    out = Path(f"models/{args.country}_v1.pkl")
    out.parent.mkdir(exist_ok=True)
    # Save pipeline + feature list together
    joblib.dump({"model": pipe, "features": features, "target": args.target, "country": args.country}, out)
    print(f"\nSaved -> {out}")
    print("Next: streamlit run app/app.py")

if __name__ == "__main__":
    main()
