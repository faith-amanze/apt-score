"""AptScore demo — Streamlit. Uses the REAL trained model."""
import streamlit as st
st.set_page_config(page_title="AptScore", page_icon="💳")
st.title("AptScore — Turn your hustle into a credit score")
st.caption("SDG 8: Decent Work & Economic Growth • Nigeria pilot • Real model: Findex 2025 Nigeria, ROC-AUC 0.982")

# Friendly names for the raw Findex columns
FRIENDLY = {
    "anydigpayment": "Uses digital payments",
    "internet_use": "Uses internet",
    "internet": "Uses internet",
    "urbanicity": "Lives in urban area",
    "saved": "Saved money last year",
    "borrowed": "Borrowed money last year",
    "receive_wages": "Receives wages / salary",
    "wages": "Receives wages / salary",
    "receive_transfers": "Receives transfers / family money",
    "transfers": "Receives transfers / family money",
    "educ": "Education level",
    "inc_q": "Income group",
    "age": "Age",
    "female": "Gender",
    "emp_in": "Works / runs a business",
}

def friendly_reason(r):
    # r looks like "anydigpayment helps your score"
    # or "anydigpayment lowers your score"
    for key, label in FRIENDLY.items():
        if r.startswith(key):
            return r.replace(key, label, 1)
    return r

country = st.selectbox("Country", ["nigeria"])
st.subheader("1. Tell us about you")

col1, col2 = st.columns(2)
with col1:
    female = st.selectbox("Gender", ["Male", "Female"])
    female_val = 1 if female == "Female" else 0
    age = st.number_input("Age", value=32, min_value=15, max_value=90)
    educ = st.selectbox("Education level", [1, 2, 3, 4], format_func=lambda x: {1:"No formal / Primary", 2:"Secondary", 3:"Post-secondary", 4:"University+"}[x])
    inc_q = st.selectbox("Income group", [1, 2, 3, 4, 5], format_func=lambda x: {1:"Poorest", 2:"2nd", 3:"Middle", 4:"4th", 5:"Richest"}[x])
    emp_in = st.selectbox("Do you work / run a business?", ["Yes", "No"])
    emp_val = 1 if emp_in == "Yes" else 0
    urban = st.selectbox("Where do you live?", ["Urban", "Rural"])
    urbanicity = 2 if urban == "Urban" else 1
with col2:
    saved = st.selectbox("Did you save money in the last year?", ["Yes", "No"])
    saved_val = 1 if saved == "Yes" else 0
    borrowed = st.selectbox("Did you borrow money in the last year?", ["Yes", "No"])
    borrowed_val = 1 if borrowed == "Yes" else 0
    anydig = st.selectbox("Do you use any digital payment?", ["Yes", "No"])
    anydig_val = 1 if anydig == "Yes" else 0
    internet = st.selectbox("Do you use internet?", ["Yes", "No"])
    internet_val = 1 if internet == "Yes" else 0
    wages = st.selectbox("Do you receive wages / salary?", ["Yes", "No"])
    wages_val = 1 if wages == "Yes" else 0
    transfers = st.selectbox("Do you receive transfers / money from family?", ["Yes", "No"])
    transfers_val = 1 if transfers == "Yes" else 0

if st.button("Get my AptScore", type="primary"):
    from src.predict import predict_with_reasons
    row = {
        "female": female_val,
        "age": age,
        "educ": educ,
        "inc_q": inc_q,
        "emp_in": emp_val,
        "urbanicity": urbanicity,
        "saved": saved_val,
        "borrowed": borrowed_val,
        "anydigpayment": anydig_val,
        "internet_use": internet_val,
        "receive_wages": wages_val,
        "receive_transfers": transfers_val,
    }
    try:
        result = predict_with_reasons(country, row)
        st.success(f"Your AptScore: **{result['score']} / 850**")
        st.write(result["band"])
        st.write("**Top 3 reasons (from the real model):**")
        for i, r in enumerate(result["top_3_reasons"], 1):
            st.write(f"{i}. {friendly_reason(r)}")
        st.caption(f"Model probability: {result['probability']} • Model: Logistic Regression, Findex 2025 Nigeria (1000 people)")
    except FileNotFoundError:
        st.error("Model not found. Run first: py -m src.train --country nigeria --target account --data data/nigeria/Findex_Microdata_2025_updateNigeria.csv")
    except Exception as e:
        st.error(f"Error: {e}")

st.divider()
st.write("Worker pays ₦200-₦500 for a score • Lender pays to check it • Human makes final loan decision")
st.caption("V1 predicts: Has an account (proves method). V2 will predict: Repaid on time (from 200-trader pilot).")
