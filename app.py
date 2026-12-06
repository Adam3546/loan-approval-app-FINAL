import os
import pickle

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL_PATH = "my_model.pkl"            # final Decision Tree (class_weight='balanced')
ROUTING_MODEL_PATH = "routing_model.pkl"  # unweighted tree (dt_nobal) -> realistic probabilities for lender routing
CUTOFF = 0.70                          # cutoff chosen in the notebook
PAYOUTS = {"A": 250, "B": 350, "C": 150}

REASONS = ["cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation",
           "home_improvement", "major_purchase", "other"]          # spelling matches the dataset
STATUSES = ["full_time", "part_time", "unemployed"]
SECTORS = ["Unknown", "communication_services", "consumer_discretionary", "consumer_staples", "energy",
           "financials", "health_care", "industrials", "information_technology", "materials",
           "real_estate", "utilities"]
# The notebook trained the final tree on NEGATED FICO and income (X_train_vis) so the tree diagram reads
# "approval-favorable = left branch". The app must apply the same transformation before predicting.
NEGATED = ["FICO_score", "Monthly_Gross_Income"]


# ---- LOGIC (pure pandas, no Streamlit calls) ------------------------------
def build_features(columns, applicant, lender, negate=True):
    """Build a 1-row DataFrame with the same columns/order as the training matrix (get_dummies, drop_first=True)."""
    row = {c: 0 for c in columns}
    for col in ["Requested_Loan_Amount", "FICO_score", "Monthly_Gross_Income",
                "Monthly_Housing_Payment", "Ever_Bankrupt_or_Foreclose"]:
        row[col] = applicant[col]
    # one-hot columns; a baseline category (Reason=cover_an_unexpected_cost, Status=full_time,
    # Sector=Unknown, Lender=A) simply has all of its dummies at 0
    for prefix, value in [("Reason", applicant["Reason"]),
                          ("Employment_Status", applicant["Employment_Status"]),
                          ("Employment_Sector", applicant["Employment_Sector"]),
                          ("Lender", lender)]:
        name = f"{prefix}_{value}"
        if name in row:
            row[name] = 1
    if negate:
        for col in NEGATED:
            row[col] = -row[col]
    return pd.DataFrame([row], columns=list(columns))


# ---- UI ----------------------------------------------------------------------
@st.cache_resource
def load(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


model = load(MODEL_PATH)
routing_model = load(ROUTING_MODEL_PATH)
if model is None:
    st.error(f"Could not find {MODEL_PATH}. Make sure it is in the same folder as app.py in the GitHub repo.")
    st.stop()
COLUMNS = list(model.feature_names_in_)

st.title("Loan Approval Predictor")
st.write("Enter an applicant's details to estimate the probability that the loan is approved, "
         "and see which lender would give the highest expected payout.")

c1, c2 = st.columns(2)
with c1:
    reason = st.selectbox("Reason for loan", REASONS, format_func=lambda s: s.replace("_", " ").title())
    requested = st.number_input("Requested loan amount ($)", min_value=5000, max_value=2500000, value=40000, step=1000)
    fico = st.slider("FICO score", 300, 850, 650)
    income = st.number_input("Monthly gross income ($)", min_value=0, max_value=20000, value=5000, step=100)
    housing = st.number_input("Monthly housing payment ($)", min_value=0, max_value=50000, value=1500, step=50)
with c2:
    status = st.selectbox("Employment status", STATUSES, format_func=lambda s: s.replace("_", " ").title())
    sector = st.selectbox("Employment sector", SECTORS, format_func=lambda s: s.replace("_", " ").title())
    bankrupt = st.radio("Ever bankrupt or foreclosed?", ["No", "Yes"], horizontal=True)
    lender = st.selectbox("Lender", list(PAYOUTS))

applicant = {"Reason": reason, "Requested_Loan_Amount": float(requested), "FICO_score": float(fico),
             "Monthly_Gross_Income": float(income), "Monthly_Housing_Payment": float(housing),
             "Employment_Status": status, "Employment_Sector": sector,
             "Ever_Bankrupt_or_Foreclose": 1 if bankrupt == "Yes" else 0}

if st.button("Predict"):
    prob = model.predict_proba(build_features(COLUMNS, applicant, lender, negate=True))[0, 1]
    st.subheader(f"Lender {lender}: approval score {prob:.1%}")
    if prob >= CUTOFF:
        st.success(f"Prediction: APPROVED (score {prob:.1%} >= cutoff {CUTOFF:.0%})")
    else:
        st.error(f"Prediction: DENIED (score {prob:.1%} < cutoff {CUTOFF:.0%})")

    if routing_model is not None:
        rows = []
        for code, pay in PAYOUTS.items():
            p = routing_model.predict_proba(build_features(list(routing_model.feature_names_in_), applicant, code, negate=False))[0, 1]
            rows.append({"Lender": code, "Approval probability": p, "Payout if approved": pay, "Expected payout": p * pay})
        table = pd.DataFrame(rows).set_index("Lender")
        st.write(f"**Lender routing: send this applicant to Lender {table['Expected payout'].idxmax()}** (highest expected payout)")
        st.dataframe(table.style.format({"Approval probability": "{:.1%}", "Payout if approved": "${:,.0f}",
                                         "Expected payout": "${:,.2f}"}))
    st.caption("The approval score comes from a class-weighted decision tree, so it is a ranking score rather than a "
               "calibrated probability. The routing table uses an unweighted tree for realistic probabilities.")
