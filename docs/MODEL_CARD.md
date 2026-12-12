# Model Card — AptScore v1 (Nigeria)

- **Purpose:** Predict who is likely to repay a small loan, to give informal workers a portable score.
- **Model:** Logistic regression first (explainable). Random forest only as comparison.
- **Target v1:** has bank account (Findex, proves method). **Target v2:** repaid_on_time (pilot).
- **Data:** Findex 2025 Nigeria (~1,000 adults) + pilot 200 traders, Lagos, with consent.
- **Fairness:** Report ROC-AUC by gender, rural/urban, business type. If gap > 0.05, do not ship.
- **Limits:** Survey data != repayment data. Model is a decision aid, not a decision. Human validates.
- **Privacy:** No contacts/photos/messages. NDPA 2023: user gets explanation + can request correction.
