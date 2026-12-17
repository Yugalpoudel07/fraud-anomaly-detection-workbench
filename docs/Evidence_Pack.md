# Evidence Pack: Fraud Anomaly Detection Workbench

This file collects the proof that the project works: test results, the final metrics from the executed notebooks, the app checks and the list of screenshots.
Every number below was copied from the outputs of the notebooks after running them top to bottom.

## 1. Environment
| Item | Version |
|---|---|
| Python | 3.12.4 (the pinned versions support 3.12 to 3.14) |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| scikit-learn | 1.10.0 (same version used to save `model.pkl`) |
| streamlit | 1.68.0 |
| matplotlib / seaborn / scipy | 3.11.2 / 0.13.2 / 1.18.1 |
| pytest | 9.2.0 |

## 2. Data
| Item | Value |
|---|---|
| Source | Kaggle, `shivamb/vehicle-claim-fraud-detection`, file `fraud_oracle.csv` (3.6 MB), licence CC0, source listed as Oracle |
| Rows × columns | 15,420 × 33 |
| Fraud claims | 923 (5.99%) |
| After cleaning | 15,419 claims (1 row with a `'0'` claim date removed) |

## 3. Notebook execution
All three notebooks were executed from top to bottom with no errors:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_collection_and_cleaning.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_feature_selection_and_modelling.ipynb
```

| Notebook | Steps | Output files |
|---|---|---|
| 01 Data collection and cleaning | 1-2 | `data/processed/claims_clean.csv` (15,419 × 32), `claims_encoded.csv` (15,419 × 49), 3 charts |
| 02 EDA | 3 | 8 charts |
| 03 Feature selection and modelling | 4-6 | `app/model.pkl`, `scaler.pkl`, `iso_forest.pkl`, `settings.pkl`, `sample_claims.csv` (3,084 claims), 7 charts |

## 4. Automated tests (pytest)
Command: `pytest -v` (run from the project folder)

```text
============================= test session starts =============================
platform win32 -- Python 3.12.4, pytest-9.2.0, pluggy-1.7.0
collecting ... collected 7 items

tests/test_helpers.py::test_claim_delay_and_age_cleaning PASSED          [ 14%]
tests/test_helpers.py::test_build_features_returns_training_column_order PASSED [ 28%]
tests/test_helpers.py::test_build_features_matches_notebook_encoding PASSED [ 42%]
tests/test_helpers.py::test_probabilities_are_between_0_and_1 PASSED     [ 57%]
tests/test_helpers.py::test_risky_claim_scores_higher_than_safe_claim PASSED [ 71%]
tests/test_helpers.py::test_review_queue_is_sorted_and_has_the_right_size PASSED [ 85%]
tests/test_helpers.py::test_explain_alert_gives_reasons PASSED           [100%]

============================== 7 passed in 4.49s ==============================
```

| Test | What it proves |
|---|---|
| `test_claim_delay_and_age_cleaning` | December week 4 → January week 1 gives a delay of 1 week; Age 0 becomes 16.5 |
| `test_build_features_returns_training_column_order` | The app builds the same 28 columns in the same order; a rare make becomes `Other` |
| `test_build_features_matches_notebook_encoding` | For 500 claims, the app's encoding equals `claims_encoded.csv` from notebook 01, value for value |
| `test_probabilities_are_between_0_and_1` | The saved model gives valid probabilities |
| `test_risky_claim_scores_higher_than_safe_claim` | A claim with all EDA warning signs is High; a third-party / Liability claim is Low |
| `test_review_queue_is_sorted_and_has_the_right_size` | 10% of 40 claims = 4, sorted riskiest first, never empty |
| `test_explain_alert_gives_reasons` | 1 to 3 reasons, matching the claim's details |

## 5. Key metrics (notebook 03, test set = 3,084 claims, 185 fraud)
| Metric | Value |
|---|---|
| Features after selection | 28 (from 48) |
| Best model | Random Forest tuned with GridSearchCV: 200 trees, max depth 10, min 5 claims per leaf |
| CV PR-AUC (5-fold, training set) | 0.228 (Decision Tree 0.197, Logistic Regression 0.161) |
| Test ROC-AUC / PR-AUC | **0.822 / 0.218** (guessing: 0.500 / 0.060) |
| Train ROC-AUC / out-of-fold ROC-AUC | 0.914 / 0.817 |
| Top-5% budget | 154 checks, **37 fraud found, recall 20.0%, precision 24.0%, 4.0× random** |
| Thresholds (from out-of-fold training probabilities) | High ≥ 0.168, Medium ≥ 0.142 |
| Test risk levels | High 167 claims (23.4% fraud), Medium 153 (18.3%), Low 2,764 (4.3%) |
| Medium or High flagged | 10.4% of claims, recall 0.362, precision 0.209, F1 0.265 |
| Isolation Forest ROC-AUC | 0.512 (all columns), 0.494 (10 chosen columns): no better than guessing |

## 6. App checks (Streamlit, run locally on http://localhost:8501)
| Check | Result |
|---|---|
| App starts with `streamlit run app/app.py` | ✅ no errors in the log |
| Tab 1, default claim (policy holder at fault, Collision, deductible 400) | 11.9%, Low, reason "Policy holder at fault with a Collision policy" |
| Tab 1, risky claim (All Perils, deductible 500, address change 2 to 3 years) | **29.9%, High**, 3 reasons shown |
| Tab 2, sample file, 5% budget | 154 claims to check, **37 of 185 fraud caught (20.0%), 24.0% precision**: identical to notebook 03 |
| Scoring speed, 3,084 claims | about 0.5 seconds |
| Download button | ✅ `review_queue_top_5pct.csv` |

## 7. Screenshots and charts
- `images/app_check_claim.jpg`: Tab 1 with a High-risk claim and its reasons
- `images/app_review_queue.jpg`: Tab 2 with the 5% review queue
- `images/architecture.png`: project pipeline
- `images/01_*.png` (3), `images/02_*.png` (8), `images/03_*.png` (7): every chart from the notebooks

## 8. Reproducibility
- `random_state=42` everywhere (split, models, cross-validation folds, Randomized Search).
- The scaler, the thresholds and the tuning use the training set only. The test set is used once, at the end.
- Re-running the three notebooks re-creates every file in `data/processed/` and `app/`.
