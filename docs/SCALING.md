# Scaling — Same Code, New Country

To add a country:
1. Download Findex 2025 microdata for that country -> data/<country>/findex_2025_<country>.csv
2. Collect 200 pilot repayments in that country (see docs/PILOT_FORM.md)
3. Run: python src/train.py --country <country> --target repaid_on_time --data data/<country>/pilot.csv
4. Add country to app/app.py selectbox

Nigeria notes: banks lead (59.7% bank account vs 32.8% mobile money). Use bank transfers + OPay/Moniepoint, not mobile-money-only.
Ghana notes: mobile money stronger (78.3%). Model will weight mobile money more.
