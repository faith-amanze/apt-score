# AptScore — AI Credit Passport for Informal Workers

Turn daily hustle into a score that proves you are apt for a loan.

**SDG 8: Decent Work & Economic Growth**

## The problem
93% of Nigerian workers are informal. Only 4% of small businesses can get bank loans.
They work every day, but banks say: "We cannot see you, so we cannot trust you."

## The solution
AptScore uses AI to turn what informal workers already do — mobile money / bank transfers,
airtime top-ups, daily sales — into a 300-850 credit score in 3 minutes.

- Worker pays ₦200-₦500 for their score
- Lender pays to check the score before giving a loan
- Score is explainable: top 3 reasons shown, human makes final decision

## How it scales
Same code, new country = new data only.
```
data/nigeria/  -> models/nigeria_v1.pkl
data/ghana/    -> models/ghana_v1.pkl
```
See docs/SCALING.md

## Quickstart
```bash
pip install -r requirements.txt
# 1. Put Findex CSV here: data/nigeria/findex_2025_nigeria.csv
# 2. Train Nigeria v1 (inclusion model - proves method in new country)
python src/train.py --country nigeria --target account
# 3. Train repayment model (needs pilot data)
python src/train.py --country nigeria --target repaid_on_time --data data/nigeria/pilot_lagos_200.csv
# 4. Run app
streamlit run app/app.py
```

## Repo structure
```
app/app.py              Streamlit demo: score simulator
src/features.py         Feature definitions (same for all countries)
src/train.py            Train per-country model
src/predict.py          Score + top 3 reasons
src/score.py            Probability -> 300-850 AptScore
data/nigeria/           Findex + pilot data (not committed if sensitive)
models/                 .pkl per country
notebooks/              EDA + training walkthrough
docs/                   Model card, scaling plan, pilot form
tests/                  Sanity checks
```

## Ethics
- Score is used to reach / approve people, never to punish. Human validates every loan.
- Consent required. No contacts, photos, private messages.
- Explainable model only (logistic regression first).
- Fairness checked by gender, rural/urban, business type.
- NDPA 2023 (Nigeria): user has right to explanation.
