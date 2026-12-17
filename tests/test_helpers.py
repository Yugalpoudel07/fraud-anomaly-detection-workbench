"""
Simple tests for app/helpers.py and the saved model files.

Run from the project folder with:
  pytest -v
"""

import os
import sys
import pickle
import pandas as pd
import pytest

# make "import helpers" work: helpers.py is in the app/ folder
PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_FOLDER = os.path.join(PROJECT_FOLDER, 'app')
sys.path.insert(0, APP_FOLDER)

from helpers import build_features, explain_alert, risk_label, score_claims, review_queue  # noqa: E402


# ── load the saved files once for all tests ───────────────────────────────────
def load(name):
    with open(os.path.join(APP_FOLDER, name + '.pkl'), 'rb') as f:
        return pickle.load(f)


model = load('model')
scaler = load('scaler')
iso_forest = load('iso_forest')
settings = load('settings')
COLUMNS = settings['feature_columns']


def make_claim(**changes):
    """One ordinary claim in the original Kaggle format. Pass column=value to change a detail."""
    claim = {
        'Month': 'Mar', 'WeekOfMonth': 2, 'MonthClaimed': 'Mar', 'WeekOfMonthClaimed': 2,
        'Make': 'Toyota', 'AccidentArea': 'Urban', 'Sex': 'Male', 'Age': 40,
        'Fault': 'Third Party', 'VehiclePrice': '20000 to 29000', 'Deductible': 400,
        'Days_Policy_Accident': 'more than 30', 'PastNumberOfClaims': '2 to 4', 'AgeOfVehicle': '7 years',
        'AgentType': 'External', 'NumberOfSuppliments': 'none', 'AddressChange_Claim': 'no change',
        'BasePolicy': 'Liability',
    }
    claim.update(changes)
    return pd.DataFrame([claim])


# ── tests ─────────────────────────────────────────────────────────────────────
def test_claim_delay_and_age_cleaning():
    # accident in December week 4, claim in January week 1 → (1 month × 4) + (1 - 4) = 1 week
    X = build_features(make_claim(Month='Dec', WeekOfMonth=4, MonthClaimed='Jan', WeekOfMonthClaimed=1, Age=0), COLUMNS)
    assert X['claim_delay_weeks'].iloc[0] == 1
    # Age 0 means "not recorded" and is filled with 16.5, as in notebook 01
    assert X['Age'].iloc[0] == 16.5


def test_build_features_returns_training_column_order():
    X = build_features(make_claim(Make='Ferrari'), COLUMNS)
    assert list(X.columns) == COLUMNS
    assert X.isnull().sum().sum() == 0
    # a rare make becomes 'Other'
    assert X['Make_Other'].iloc[0] == 1


def test_build_features_matches_notebook_encoding():
    """The app must build exactly the same numbers as notebook 01 for the same claims."""
    raw_path = os.path.join(PROJECT_FOLDER, 'data', 'raw', 'fraud_oracle.csv')
    encoded_path = os.path.join(PROJECT_FOLDER, 'data', 'processed', 'claims_encoded.csv')
    if not (os.path.exists(raw_path) and os.path.exists(encoded_path)):
        pytest.skip("data files not found")

    raw = pd.read_csv(raw_path)
    raw = raw[(raw['DayOfWeekClaimed'] != '0') & (raw['MonthClaimed'] != '0')].reset_index(drop=True)
    encoded = pd.read_csv(encoded_path)

    ours = build_features(raw.head(500), COLUMNS).astype(float)
    notebook = encoded.head(500)[COLUMNS].astype(float)
    pd.testing.assert_frame_equal(ours, notebook)


def test_probabilities_are_between_0_and_1():
    scored = score_claims(make_claim(), model, scaler, iso_forest, settings)
    p = scored['fraud_probability'].iloc[0]
    assert 0 <= p <= 1


def test_risky_claim_scores_higher_than_safe_claim():
    safe = make_claim()   # third party at fault, liability policy
    risky = make_claim(Fault='Policy Holder', BasePolicy='All Perils', Deductible=500,
                       AddressChange_Claim='2 to 3 years', Days_Policy_Accident='none', Make='Accura', Age=19)
    p_safe = score_claims(safe, model, scaler, iso_forest, settings)['fraud_probability'].iloc[0]
    p_risky = score_claims(risky, model, scaler, iso_forest, settings)['fraud_probability'].iloc[0]
    assert p_risky > p_safe
    assert risk_label(p_safe, settings) == 'Low'
    assert risk_label(p_risky, settings) == 'High'


def test_review_queue_is_sorted_and_has_the_right_size():
    claims = pd.concat([make_claim(Age=a) for a in range(20, 60)], ignore_index=True)   # 40 claims
    scored = score_claims(claims, model, scaler, iso_forest, settings)
    queue = review_queue(scored, 10)
    assert len(queue) == 4   # 10% of 40
    assert queue['fraud_probability'].is_monotonic_decreasing
    assert len(review_queue(scored, 1)) == 1   # never empty


def test_explain_alert_gives_reasons():
    risky = explain_alert(make_claim(Fault='Policy Holder', BasePolicy='All Perils', Deductible=500).iloc[0])
    safe = explain_alert(make_claim().iloc[0])
    assert 1 <= len(risky) <= 3
    assert any('All Perils' in r for r in risky)
    assert any('third party' in r for r in safe)
