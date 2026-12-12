"""AptScore demo — Streamlit. Score simulator for mentors / pilot."""
import streamlit as st
st.set_page_config(page_title="AptScore", page_icon="💳")
st.title("AptScore — Turn your hustle into a credit score")
st.caption("SDG 8: Decent Work & Economic Growth • Nigeria pilot")

country = st.selectbox("Country", ["nigeria", "ghana", "kenya"])
st.subheader("1. Tell us about your business")
col1, col2 = st.columns(2)
with col1:
    avg_inflow = st.number_input("Average money in per month (₦)", value=80000, step=5000)
    txns = st.number_input("Transactions in last 90 days", value=45)
    airtime = st.number_input("Airtime top-ups per month", value=8)
with col2:
    years = st.number_input("Years in business", value=2)
    daily_sales = st.number_input("Average daily sales (₦)", value=5000)
    bills = st.slider("Bills paid on time (%)", 0, 100, 85) / 100

if st.button("Get my AptScore", type="primary"):
    # Demo scoring — replace with src/predict.py once model is trained
    # Simple transparent formula so mentors can see logic before ML
    inflow_stability = 0.7
    prob = 0.25 + 0.25 * min(years / 5, 1) + 0.25 * bills + 0.25 * min(txns / 60, 1)
    prob = max(0.05, min(0.95, prob))
    from src.score import prob_to_score, score_band
    score = prob_to_score(prob)
    st.success(f"Your AptScore: **{score} / 850**")
    st.write(score_band(score))
    st.write("**Top 3 reasons:**")
    st.write(f"1. Bills paid on time: {int(bills*100)}%")
    st.write(f"2. {years} years in business")
    st.write(f"3. {txns} transactions in 90 days")
    st.info("Demo formula. Real model: python src/train.py --country nigeria")
st.divider()
st.write("Worker pays ₦200-₦500 for a score • Lender pays to check it • Human makes final loan decision")
