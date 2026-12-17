"""
helpers.py
==========
Small functions used by the Streamlit app (app.py) and by the tests.

  build_features()  → turns claims in the original Kaggle format into the columns the model expects
  risk_label()      → Low / Medium / High from the fraud probability
  explain_alert()   → up to 3 plain-English reasons for one claim
  score_claims()    → probability, risk level, unusual flag and reasons for many claims
  review_queue()    → the top X% riskiest claims (the review budget)

The steps in build_features() are the same as in notebook 01 (cleaning and encoding).
"""

import pandas as pd


# ── The same maps as notebook 01 ──────────────────────────────────────────────
MONTH_NUMBER = {'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
                'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}

# label encoding (two values)
YES_NO_MAPS = {
    'Sex': {'Male': 1, 'Female': 0},
    'AccidentArea': {'Urban': 1, 'Rural': 0},
    'Fault': {'Policy Holder': 1, 'Third Party': 0},
    'AgentType': {'External': 1, 'Internal': 0},
}

# ordinal encoding (ranges keep their order)
ORDINAL_MAPS = {
    'VehiclePrice': {'less than 20000': 1, '20000 to 29000': 2, '30000 to 39000': 3,
                     '40000 to 59000': 4, '60000 to 69000': 5, 'more than 69000': 6},
    'Days_Policy_Accident': {'none': 0, '1 to 7': 1, '8 to 15': 2, '15 to 30': 3, 'more than 30': 4},
    'PastNumberOfClaims': {'none': 0, '1': 1, '2 to 4': 2, 'more than 4': 3},
    'AgeOfVehicle': {'new': 0, '2 years': 2, '3 years': 3, '4 years': 4, '5 years': 5,
                     '6 years': 6, '7 years': 7, 'more than 7': 8},
    'NumberOfSuppliments': {'none': 0, '1 to 2': 1, '3 to 5': 2, 'more than 5': 3},
    'AddressChange_Claim': {'no change': 0, 'under 6 months': 1, '1 year': 2, '2 to 3 years': 3, '4 to 8 years': 4},
}

MAKE_SPELLING = {'Accura': 'Acura', 'Mecedes': 'Mercedes', 'Nisson': 'Nissan', 'Porche': 'Porsche'}

# columns a CSV must have so the app can score it
REQUIRED_COLUMNS = ['Month', 'WeekOfMonth', 'MonthClaimed', 'WeekOfMonthClaimed', 'Make', 'AccidentArea', 'Sex',
                    'Age', 'Fault', 'VehiclePrice', 'Deductible', 'Days_Policy_Accident', 'PastNumberOfClaims',
                    'AgeOfVehicle', 'AgentType', 'NumberOfSuppliments', 'AddressChange_Claim', 'BasePolicy']


def claim_delay_weeks(raw):
    """Weeks between the accident and the claim, from 0 to 12 (same as notebook 01)."""
    months_between = (raw['MonthClaimed'].map(MONTH_NUMBER) - raw['Month'].map(MONTH_NUMBER)) % 12
    delay = months_between * 4 + (raw['WeekOfMonthClaimed'] - raw['WeekOfMonth'])
    # a missing claim month ('0') gives NaN: we treat it as "same week"
    return delay.fillna(0).clip(lower=0, upper=12)


def build_features(raw, columns):
    """Turn claims in the original Kaggle format into the model's columns (same order as training)."""
    df = raw.copy()

    # 1. missing values: Age 0 means "not recorded" (all were aged 16 to 17) → 16.5
    df['Age'] = df['Age'].replace(0, 16.5)

    # 2. new feature
    df['claim_delay_weeks'] = claim_delay_weeks(df)

    # 3. car make: fix spelling, and makes the model was not trained on become 'Other'
    known_makes = [c.replace('Make_', '') for c in columns if c.startswith('Make_') and c != 'Make_Other']
    df['Make'] = df['Make'].replace(MAKE_SPELLING)
    df['Make'] = df['Make'].where(df['Make'].isin(known_makes), 'Other')

    # 4. label and ordinal encoding
    for col, mapping in {**YES_NO_MAPS, **ORDINAL_MAPS}.items():
        df[col] = df[col].map(mapping)
    df['Month'] = df['Month'].map(MONTH_NUMBER)

    # 5. one-hot encoding
    df = pd.get_dummies(df, columns=['Make', 'BasePolicy'], dtype=int)

    # 6. keep exactly the training columns in the training order
    #    (a one-hot column that is missing here, e.g. only one claim was given, is filled with 0;
    #     columns removed in feature selection are dropped)
    return df.reindex(columns=columns, fill_value=0)


def risk_label(probability, settings):
    """Low / Medium / High, using the thresholds chosen from the review budget in notebook 03."""
    if probability >= settings['high_threshold']:
        return 'High'
    elif probability >= settings['medium_threshold']:
        return 'Medium'
    else:
        return 'Low'


def explain_alert(row):
    """Return up to 3 plain-English reasons for one claim (a row in the Kaggle format).
    The fraud rates are the ones measured in notebook 02."""
    reasons = []

    # 1. the strongest signal: who was at fault, and which policy
    if row['Fault'] == 'Policy Holder' and row['BasePolicy'] == 'All Perils':
        reasons.append("Policy holder at fault with an All Perils policy (15.6% fraud in this group, average 6.0%)")
    elif row['Fault'] == 'Policy Holder' and row['BasePolicy'] == 'Collision':
        reasons.append("Policy holder at fault with a Collision policy (10.0% fraud in this group)")

    # 2. other warning signs found in the EDA
    if row['Deductible'] == 500:
        reasons.append("Deductible of 500 (17.9% fraud vs 5.8% for the usual 400)")
    if row['AddressChange_Claim'] == '2 to 3 years':
        reasons.append("Address changed 2 to 3 years before the claim (17.5% fraud)")
    if row['AddressChange_Claim'] == 'under 6 months':
        reasons.append("Address changed less than 6 months before the claim (very rare, 3 of 4 such claims were fraud)")
    if row['Days_Policy_Accident'] == 'none':
        reasons.append("Accident on the first day of the policy (16.4% fraud)")
    if row['Make'] in ['Accura', 'Acura']:
        reasons.append("Car make Acura (12.5% fraud, the highest of all makes)")
    if 0 <= row['Age'] <= 20:
        reasons.append("Young driver, 20 or younger (11.1% fraud)")
    if row['VehiclePrice'] in ['less than 20000', 'more than 69000']:
        reasons.append(f"Vehicle price {row['VehiclePrice']} (about 9% fraud vs 5% for middle prices)")
    # weeks between accident and claim (same formula as claim_delay_weeks, for one row)
    months_between = (MONTH_NUMBER.get(row['MonthClaimed'], 0) - MONTH_NUMBER.get(row['Month'], 0)) % 12
    if months_between * 4 + (row['WeekOfMonthClaimed'] - row['WeekOfMonth']) >= 2:
        reasons.append("Claim made 2 or more weeks after the accident (8.1% fraud vs 4.4% in the same week)")

    # 3. no warning sign: say why the claim looks safe
    if len(reasons) == 0:
        if row['Fault'] == 'Third Party':
            reasons.append("A third party was at fault (only 0.9% of these claims were fraud)")
        elif row['BasePolicy'] == 'Liability':
            reasons.append("Liability policy (only 0.7% of these claims were fraud)")
        else:
            reasons.append("No common warning sign found")

    return reasons[:3]


def score_claims(raw, model, scaler, iso_forest, settings):
    """Score many claims. Returns the claims sorted from the riskiest to the safest."""
    X = build_features(raw, settings['feature_columns'])
    X_scaled = scaler.transform(X)

    # fraud probability from the Random Forest
    probability = model.predict_proba(X_scaled)[:, 1]

    # unusual flag from the Isolation Forest (-1 = unusual); it was trained on the scaled iso columns
    unusual = iso_forest.predict(X_scaled[:, settings['iso_index']]) == -1

    scored = raw.copy()
    scored['fraud_probability'] = probability
    scored['risk_level'] = [risk_label(p, settings) for p in probability]
    scored['unusual_flag'] = unusual
    scored['reasons'] = ['; '.join(explain_alert(row)) for _, row in raw.iterrows()]

    # sort on the exact probability first, then round it for display
    scored = scored.sort_values('fraud_probability', ascending=False).reset_index(drop=True)
    scored['fraud_probability'] = scored['fraud_probability'].round(3)
    return scored


def review_queue(scored, budget_percent):
    """The top budget_percent % of the scored claims (scored must already be sorted, riskiest first)."""
    n_review = max(1, int(len(scored) * budget_percent / 100))
    return scored.head(n_review)
