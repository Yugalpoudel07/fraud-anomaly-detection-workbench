"""
app.py
======
Streamlit web app: Fraud Anomaly Detection Workbench (vehicle insurance claims).

Tab 1  Check one claim  → fraud probability, Low/Medium/High risk, unusual flag, plain-English reasons
Tab 2  Review queue     → score a whole CSV of claims, choose the review budget (%), download the list to check

Files needed in this folder (all saved by notebooks/03_feature_selection_and_modelling.ipynb):
  model.pkl          → tuned Random Forest
  scaler.pkl         → StandardScaler used in training
  iso_forest.pkl     → Isolation Forest (trained without labels, used only as an information flag)
  settings.pkl       → feature columns, risk thresholds, test results
  sample_claims.csv  → the test set in the original Kaggle format (for the demo)
  helpers.py         → small functions: build_features(), explain_alert(), ...

Run with:
  streamlit run app.py
"""

import os
import sys
import pickle
import pandas as pd
import streamlit as st

# ── Page Setup ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fraud Anomaly Detection Workbench", page_icon="🔎", layout="wide")

st.title("🔎 Fraud Anomaly Detection Workbench")
st.write("Score **vehicle insurance claims** for fraud risk, see **why** a claim looks risky, "
         "and build a review queue that fits your fraud team's review budget.")


# ── Load the saved model files ────────────────────────────────────────────────
# the folder where this app.py file is
# (Streamlit Cloud runs the app from the main repo folder, not from app/,
#  so we build the full path to every file)
APP_FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_FOLDER)   # so "import helpers" always finds helpers.py

from helpers import REQUIRED_COLUMNS, explain_alert, score_claims, review_queue  # noqa: E402


@st.cache_resource   # load the files only once, not on every click
def load_files():
    files = {}
    for name in ['model', 'scaler', 'iso_forest', 'settings']:
        with open(os.path.join(APP_FOLDER, name + '.pkl'), 'rb') as f:
            files[name] = pickle.load(f)
    return files


files = load_files()
model = files['model']
scaler = files['scaler']
iso_forest = files['iso_forest']
settings = files['settings']

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

tab1, tab2 = st.tabs(["1️⃣ Check one claim", "2️⃣ Review queue"])


# ── Tab 1: Check one claim ────────────────────────────────────────────────────
with tab1:
    st.subheader("Claim details")

    # three columns so the form looks clean
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Accident and claim**")
        fault = st.selectbox("Who was at fault?", ["Policy Holder", "Third Party"])
        accident_area = st.selectbox("Accident area", ["Urban", "Rural"])
        month = st.selectbox("Month of the accident", MONTHS, index=2)
        week = st.slider("Week of the month (accident)", min_value=1, max_value=5, value=2)
        month_claimed = st.selectbox("Month the claim was made", MONTHS, index=2)
        week_claimed = st.slider("Week of the month (claim)", min_value=1, max_value=5, value=3)

    with col2:
        st.markdown("**Policy and vehicle**")
        base_policy = st.selectbox("Policy", ["Collision", "All Perils", "Liability"])
        deductible = st.selectbox("Deductible", [400, 500, 700, 300])
        days_policy = st.selectbox("Days from policy start to accident",
                                   ["more than 30", "15 to 30", "8 to 15", "1 to 7", "none"])
        make = st.selectbox("Car make", ["Pontiac", "Toyota", "Honda", "Mazda", "Chevrolet", "Accura", "Ford",
                                         "VW", "Dodge", "Saab", "Mercury", "Saturn", "Nisson", "BMW", "Jaguar",
                                         "Porche", "Mecedes", "Ferrari", "Lexus"],
                            help="Spelled as in the Kaggle file (Accura = Acura). Rare makes count as 'Other'.")
        vehicle_price = st.selectbox("Vehicle price", ["20000 to 29000", "30000 to 39000", "less than 20000",
                                                       "40000 to 59000", "60000 to 69000", "more than 69000"])
        vehicle_age = st.selectbox("Age of the vehicle", ["7 years", "more than 7", "6 years", "5 years",
                                                          "4 years", "3 years", "2 years", "new"])

    with col3:
        st.markdown("**Driver and history**")
        age = st.number_input("Driver age", min_value=16, max_value=80, value=40)
        sex = st.selectbox("Sex", ["Male", "Female"])
        past_claims = st.selectbox("Past number of claims", ["none", "1", "2 to 4", "more than 4"])
        address_change = st.selectbox("Address change before the claim",
                                      ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"])
        supplements = st.selectbox("Number of supplements", ["none", "1 to 2", "3 to 5", "more than 5"])
        agent = st.selectbox("Agent type", ["External", "Internal"])

    if st.button("Check claim", type="primary"):

        # 1. Build one row in the same format as the Kaggle file
        new_claim = pd.DataFrame({
            'Month': [month], 'WeekOfMonth': [week], 'MonthClaimed': [month_claimed],
            'WeekOfMonthClaimed': [week_claimed], 'Make': [make], 'AccidentArea': [accident_area],
            'Sex': [sex], 'Age': [age], 'Fault': [fault], 'VehiclePrice': [vehicle_price],
            'Deductible': [deductible], 'Days_Policy_Accident': [days_policy],
            'PastNumberOfClaims': [past_claims], 'AgeOfVehicle': [vehicle_age], 'AgentType': [agent],
            'NumberOfSuppliments': [supplements], 'AddressChange_Claim': [address_change],
            'BasePolicy': [base_policy],
        })

        # 2. Score it (same steps as the review queue)
        result = score_claims(new_claim, model, scaler, iso_forest, settings).iloc[0]

        # 3. Show the result
        st.subheader("Result")
        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud probability", f"{result['fraud_probability'] * 100:.1f}%",
                  help=f"Average claim: {settings['fraud_rate'] * 100:.1f}% are fraud")
        m2.metric("Risk level", result['risk_level'])
        m3.metric("Unusual details (Isolation Forest)", "⚠️ Unusual" if result['unusual_flag'] else "Normal",
                  help="Information only: in testing, this flag was not better than guessing at finding fraud.")

        if result['risk_level'] == 'High':
            st.error("🔴 **High risk**: in the top 5% riskiest claims. Send to the fraud team for review.")
        elif result['risk_level'] == 'Medium':
            st.warning("🟠 **Medium risk**: in the top 5-10%. Review if there is time.")
        else:
            st.success("🟢 **Low risk**: no review needed.")

        st.write("**Why?**")
        for reason in explain_alert(new_claim.iloc[0]):
            st.write("- " + reason)


# ── Tab 2: Review queue ───────────────────────────────────────────────────────
with tab2:
    st.subheader("Build a review queue")
    st.write("Upload a CSV in the original Kaggle format (`fraud_oracle.csv` columns), or use the built-in sample "
             "(the 3,084 claims of the test set, never seen by the model during training).")

    uploaded = st.file_uploader("Upload claims (CSV)", type="csv")

    if uploaded is not None:
        claims = pd.read_csv(uploaded)
    else:
        claims = pd.read_csv(os.path.join(APP_FOLDER, 'sample_claims.csv'))
        st.caption("Using the sample file: sample_claims.csv")

    # stop with a clear message if columns are missing
    missing = [c for c in REQUIRED_COLUMNS if c not in claims.columns]
    if missing:
        st.error("These columns are missing in the CSV: " + ", ".join(missing))
        st.stop()

    budget = st.slider("Review budget: % of claims the team can check", min_value=1, max_value=30, value=5)

    scored = score_claims(claims, model, scaler, iso_forest, settings)
    queue = review_queue(scored, budget)

    c1, c2, c3 = st.columns(3)
    c1.metric("Claims scored", f"{len(scored):,}")
    c2.metric("Claims to check", f"{len(queue):,}")
    c3.metric("High risk in the queue", f"{(queue['risk_level'] == 'High').sum():,}")

    # if the file has the real answer (like the sample), show how much fraud the queue catches
    if 'FraudFound_P' in scored.columns:
        caught = queue['FraudFound_P'].sum()
        total = scored['FraudFound_P'].sum()
        random_rate = total / len(scored) * 100
        st.info(f"This file has the real answer: the queue catches **{caught} of {total} fraud claims "
                f"({caught / total * 100:.1f}%)**, and **{caught / len(queue) * 100:.1f}%** of the checks are real fraud "
                f"(checking at random: {random_rate:.1f}%).")

    # show the most useful columns first
    show_columns = ['fraud_probability', 'risk_level', 'reasons', 'Fault', 'BasePolicy', 'Deductible',
                    'AddressChange_Claim', 'Age', 'Make', 'VehiclePrice', 'unusual_flag']
    for extra in ['PolicyNumber', 'FraudFound_P']:
        if extra in queue.columns:
            show_columns.append(extra)

    st.dataframe(queue[show_columns], width='stretch', hide_index=True)

    st.download_button(
        "⬇️ Download review queue (CSV)",
        data=queue[show_columns].to_csv(index=False),
        file_name=f"review_queue_top_{budget}pct.csv",
        mime="text/csv"
    )


# ── Footer ────────────────────────────────────────────────────────────────────
st.caption(f"Model: Random Forest (tuned with GridSearchCV) • test ROC-AUC {settings['test_roc_auc']:.3f}, "
           f"PR-AUC {settings['test_pr_auc']:.3f} • top-5% review budget catches {settings['recall_at_5'] * 100:.1f}% of fraud "
           "• data: Vehicle Insurance Claim Fraud (Kaggle, CC0), claims from 1994-1996")
