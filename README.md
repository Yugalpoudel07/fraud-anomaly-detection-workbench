# Fraud Anomaly Detection Workbench 🔎

<p align="center">
  <img src="images/app_review_queue.jpg" alt="Fraud Anomaly Detection Workbench - review queue" width="85%"/>
</p>

A complete data science project that **ranks vehicle insurance claims by fraud risk**, explains every alert in plain English, and turns the model into a
**review queue that fits the size of a fraud team**. It follows every step of a data science workflow:

1. data collection and exploration
2. cleaning and transformation: missing values, inconsistent data, outliers, encoding, scaling, a new feature
3. EDA
4. feature selection: correlation, chi-square, feature importance and domain knowledge
5. five classification models
6. cross-validation with Grid and Randomized Search
7. a **review-budget analysis**, the project's differentiator
8. an **Isolation Forest** test
9. pytest tests and a **Streamlit workbench**

🌐 **Live App:** [your-app-name.streamlit.app](https://your-app-name.streamlit.app/) *(placeholder: add the link after deploying, see "Deploy" below)*

---

## 🏗️ How It Works

```mermaid
flowchart LR
    A[Kaggle CSV<br/>15,420 claims, 33 columns] --> B[01 Exploration & Cleaning<br/>hidden missing values, typos,<br/>outliers, claim_delay_weeks, encoding]
    B --> C[02 EDA<br/>fraud rates, pivot, heatmap]
    C --> D[03 Feature selection<br/>correlation, chi-square,<br/>importance: 48 → 28 columns]
    D --> E[5 models<br/>LR, KNN, NB, DT, RF]
    E --> F[5-fold CV<br/>Grid + Randomized Search]
    F --> G[Review budget<br/>top 1/2/5/10/20/30%]
    G --> H[Thresholds<br/>High = top 5%<br/>Medium = top 10%]
    D --> I[Isolation Forest<br/>no labels]
    H --> J[model.pkl, scaler.pkl,<br/>iso_forest.pkl, settings.pkl]
    I --> J
    J --> K[Streamlit Workbench<br/>check one claim + review queue]
```

## 💡 The business problem
Car insurers lose money on fraudulent claims: staged accidents, damage that happened earlier, inflated repairs. An investigator can check a
suspicious claim before it is paid, but the fraud team is small and can only check a **few percent** of all claims.

- **User:** a claims fraud investigator who needs a short, ranked list of claims to check, and the reason each one is on the list.
- **Decision:** investigate the claim before paying it, or pay it normally.
- **Success measure:** **share of all fraud caught when the team checks only the top 5%** of claims (recall at a 5% review budget), plus the share of checks that are really fraud (precision).
- **Constraints:** simple, explainable models; no paid services or API keys; no personal data stored by the app.

## 1. Dataset
- **Vehicle Insurance Claim Fraud Detection** (Kaggle, `shivamb/vehicle-claim-fraud-detection`, file `fraud_oracle.csv`, licence **CC0**; the Kaggle page lists Oracle as the source).
- **15,420 claims and 33 columns** (9 numeric, 24 text), accidents from **1994 to 1996**. One row = one claim. Target: `FraudFound_P` (1 = fraud).
- **923 fraud claims = 5.99%**. A model that always says "not fraud" is 94% accurate and useless, so accuracy is **not** used to choose the model.
- A good dataset for practice: it has **hidden missing values, spelling mistakes, contradicting columns, outliers and ranges stored as text**, so every cleaning step is needed.

## 2. Data Exploration and Cleaning (notebook 01)
| Problem found | What we did | Why |
|---|---|---|
| 1 row with claim day / month `'0'` | **Removed** | Cannot be guessed, only 1 row |
| 319 rows with `Age = 0` (all policy holders aged 16 to 17) | **Imputed 16.5** | 9.7% fraud, too important to drop; the age group gives the real age |
| Car makes misspelled (`Accura`, `Mecedes`, `Nisson`, `Porche`) | **Corrected** | Inconsistent data |
| 9 makes with fewer than 100 claims | **Grouped as `Other`** | Too rare to learn from |
| `PolicyType` repeats `BasePolicy` and contradicts `VehicleCategory` | **Removed** | Inconsistent / redundant |
| `PolicyNumber` | **Removed** | Only an ID |
| 227 ages above 73.5 (IQR rule) | **Kept** | Real older drivers, not errors |
| `claim_delay_weeks` above 12 (266 claims) | **Capped at 12** | Unreliable long delays, keep the rows |
| **New feature** `claim_delay_weeks` | Weeks between accident and claim | Longer waits go with more fraud |
| Yes/no columns | **Label encoding** (0/1) | Two values |
| Ranges stored as text (price, past claims, vehicle age, …) | **Ordinal encoding** | Keep the order |
| Make, BasePolicy, VehicleCategory, MaritalStatus | **One-hot encoding** | No order |
| Different scales | **StandardScaler**, fitted on the training set only (notebook 03) | KNN and LR need it |

Result: **15,419 claims**, saved as `data/processed/claims_clean.csv` (readable, for EDA) and `claims_encoded.csv` (49 number columns).

## 3. Key EDA Findings (notebook 02)
| Signal | Finding |
|---|---|
| **Fault** | Policy holder at fault: **7.9% fraud** vs third party **0.9%**. 96.0% of all fraud has the policy holder at fault. |
| **Policy** | All Perils **10.2%**, Collision 7.3%, Liability only **0.7%**. |
| **Fault × policy** | Policy holder at fault with Collision or All Perils = **45.1% of claims but 92.2% of all fraud** (All Perils: 15.6%). |
| Address change 2 to 3 years before the claim | **17.5%** fraud (291 claims) |
| Deductible 500 | **17.9%** fraud vs 5.8% for the usual 400 |
| Accident on the first day of the policy | **16.4%** fraud (55 claims) |
| Young driver (16 to 20) | **11.1%** fraud |
| Claim delay | Same week **4.4%**, 1 week 7.0%, 2+ weeks **8.1%** (our new feature works) |
| No difference | Marital status, driver rating, number of cars, day and week of the accident |
| Trend | Fraud rate falls **6.7% → 5.8% → 5.2%** from 1994 to 1996 |

<p align="center">
  <img src="images/02_pivot_fault_policy.png" alt="Fraud rate by fault and policy" width="55%"/>
</p>

## 4. Feature Selection (notebook 03)
- **Correlation:** 3 redundant pairs: Age / AgeOfPolicyHolder **0.94**, VehicleCategory_Sport / BasePolicy_Liability **0.94**, Month / MonthClaimed **0.83**. We keep Age, BasePolicy and Month.
- **Chi-square test:** 11 columns **not linked** to fraud (p ≥ 0.05): RepNumber, DayOfWeek, DayOfWeekClaimed, Days_Policy_Claim, PoliceReportFiled, WeekOfMonth, WeekOfMonthClaimed, NumberOfCars, DriverRating, MaritalStatus, WitnessPresent.
- **Feature importance** (Random Forest) and **domain knowledge**: RepNumber is an ID (the insurance rep's number), and `Year` cannot help score future claims.
- **48 → 28 columns** kept (20 removed).

## 5. Models and Results (test set = 3,084 claims, 185 fraud)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | CV PR-AUC |
|---|---|---|---|---|---|---|---|
| Baseline (always "not fraud") | 0.940 | 0 | 0 | 0 | 0.500 | 0.060 | - |
| Logistic Regression (balanced) | 0.617 | 0.126 | 0.903 | 0.221 | 0.793 | 0.142 | 0.154 |
| KNN (k = 15) | 0.939 | 0.200 | 0.005 | 0.011 | 0.752 | 0.134 | 0.138 |
| Naive Bayes | 0.770 | 0.147 | 0.589 | 0.235 | 0.769 | 0.131 | 0.141 |
| Decision Tree (depth 6, balanced) | 0.618 | 0.130 | 0.941 | 0.228 | 0.809 | 0.173 | 0.191 |
| Random Forest (balanced) | 0.765 | 0.155 | 0.654 | 0.250 | 0.822 | 0.195 | 0.191 |
| Logistic Regression (Randomized Search) | 0.625 | 0.129 | 0.914 | 0.226 | 0.795 | 0.149 | 0.161 |
| Decision Tree (Grid Search) | 0.940 | 0.500 | 0.043 | 0.080 | 0.782 | 0.182 | 0.197 |
| **Random Forest (Grid Search)** ✅ | 0.940 | 0 | 0 | 0 | **0.822** | **0.218** | **0.228** |

*Accuracy, precision, recall and F1 use the default 0.5 threshold. CV = 5-fold stratified cross-validation on the training set, scored with PR-AUC.*

- **Accuracy is misleading:** KNN has 0.939 accuracy but catches 1 fraud claim out of 185.
- The **tuned Random Forest** is best on cross-validation **and** on the test set. Its probabilities are small (fraud is rare), so none reaches 0.5:
  we never use 0.5. We use the ranking and choose the threshold from the review budget.
- Tuning: Grid Search over 36 Random Forest settings (best: 200 trees, max depth 10, min 5 claims per leaf), 48 Decision Tree settings, and Randomized Search over 20 values of the Logistic Regression `alpha`.

## 6. ⭐ Differentiator: the review budget
A fraud team cannot check every claim. So instead of "F1 at 0.5", the project asks: **if the team checks only the top X% riskiest claims, how much fraud do they catch?**

| Review budget | Claims checked | Fraud found | Recall | Precision | vs random |
|---|---|---|---|---|---|
| Top 1% | 30 | 11 | 5.9% | **36.7%** | 6.1× |
| Top 2% | 61 | 20 | 10.8% | 32.8% | 5.5× |
| **Top 5%** | **154** | **37** | **20.0%** | **24.0%** | **4.0×** |
| Top 10% | 308 | 65 | 35.1% | 21.1% | 3.5× |
| Top 20% | 616 | 100 | 54.1% | 16.2% | 2.7× |
| Top 30% | 925 | 140 | 75.7% | 15.1% | 2.5× |

<p align="center">
  <img src="images/03_review_budget.png" alt="Review budget vs fraud caught" width="60%"/>
</p>

**In business words:** checking the 5% riskiest claims finds **1 fraud in every 4 checks**, while checking at random finds 1 in 17. Every check is **4 times more useful**.
A team that can check 30% of claims catches three quarters of all fraud.

**Decision thresholds**, chosen on the **training data** (out-of-fold probabilities), not on the test set:

| Risk level | Probability | Test claims | Fraud rate |
|---|---|---|---|
| 🔴 High (top 5%) | ≥ **0.168** | 167 | **23.4%** |
| 🟠 Medium (top 5 to 10%) | ≥ **0.142** | 153 | 18.3% |
| 🟢 Low | below 0.142 | 2,764 | 4.3% |

Medium or High together catch **36.2% of fraud with F1 0.265**, better than every model at the 0.5 threshold.

## 7. Isolation Forest: an honest negative result
The Isolation Forest learns "normal" claims without labels and flags unusual ones. On this data it is **no better than guessing**
(ROC-AUC **0.512** with all columns, **0.494** with 10 chosen columns). Fraudulent claims here have **normal-looking details**: they differ only in
**combinations** (fault × policy × deductible) that need the label to learn. So the supervised Random Forest is the main tool, and the Isolation Forest
is kept in the app only as a clearly labelled **information flag**, never for the risk level.

## 8. Final model and why
**Random Forest (tuned with GridSearchCV):** 200 trees, `max_depth=10`, `min_samples_leaf=5`.
- Best PR-AUC on cross-validation (0.228) and on the test set (0.218, guessing = 0.060), and the best ROC-AUC (0.822).
- Fraud depends on **combinations** of details, which trees learn and a straight-line model cannot.
- Top features: **Fault (0.167), Age (0.120), BasePolicy Liability (0.108)**, then Month, claim_delay_weeks, BasePolicy All Perils and Deductible: the same signals found in EDA.

<p align="center">
  <img src="images/03_feature_importance_final.png" alt="Feature importance" width="55%"/>
</p>

## 9. The Streamlit Workbench (deployment)
- **Tab 1 · Check one claim:** a form with 18 claim details, giving the fraud probability, the Low / Medium / High risk level, the unusual-details flag and up to 3 plain-English reasons.
  Example reasons: *"Policy holder at fault with an All Perils policy (15.6% fraud in this group)"*, *"Deductible of 500 (17.9% fraud vs 5.8%)"*.
- **Tab 2 · Review queue:** upload a claims CSV (or use the built-in test-set sample), choose the review budget with a slider (1-30%), get a ranked list with reasons and download it.
  With the sample file and a 5% budget, the queue catches **37 of 185 fraud claims (20.0%)** and **24.0%** of the checks are fraud, exactly as in the notebook.

<p align="center">
  <img src="images/app_check_claim.jpg" alt="Check one claim" width="80%"/>
</p>

## 10. Validation and quality
- **7 pytest tests** (`tests/test_helpers.py`):
  - claim delay and age cleaning
  - column order
  - the app's encoding equals notebook 01 for 500 claims
  - probabilities are in [0, 1]
  - a risky claim scores above a safe one
  - the review queue is sorted and the right size
  - the plain-English reasons
  
  **All 7 pass** (see `docs/Evidence_Pack.md`).
- All three notebooks run top to bottom with `jupyter nbconvert --execute`. Every number in this README comes from their outputs.
- The scaler and the thresholds are fitted on training data only. The split is stratified. Cross-validation is used to choose the model.

## 11. Security and privacy
- No names, addresses or ID numbers are used by the model (`PolicyNumber` and `RepNumber` are removed).
- The app stores nothing: uploaded files stay in memory for the session. No API keys, no external services.

## ⚠️ Limitations
- **Weak signals:** every correlation with fraud is below 0.16, so even the best model catches only 20% of fraud at a 5% budget. It is a **prioritisation tool**, not an automatic decision.
- **Old data (1994-1996)** and the fraud rate changes over time; a real insurer must retrain on recent claims.
- **Some overfitting:** train ROC-AUC 0.914 vs test 0.822. The test, out-of-fold (0.817) and CV scores are the honest numbers.
- The split is random, not by time. In production the model should be tested on later claims than it was trained on.
- The Kaggle page lists Oracle as the source but gives no further detail, so we cannot verify how the data was collected.

## 🗺️ Roadmap
1. **Gen AI investigator note:** an LLM writes a short case note for each High-risk claim from the reasons and claim details (no personal data in the prompt).
2. **Retraining and monitoring:** retrain on newly confirmed fraud, track recall at the 5% budget each month, alert on drift.
3. **Better features:** claim amount, repair shop and claim history per customer and per vehicle.
4. **Feedback loop:** investigators mark each checked claim as fraud / not fraud in the app, which becomes new training labels.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.12 to 3.14

### Setup
1. Open a terminal in the project folder.
2. Create a virtual environment and activate it:
   ```bash
   python -m venv myenv

   # On Windows
   myenv\Scripts\activate

   # On Mac/Linux
   source myenv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r app/requirements.txt
   ```

### Get the data (only needed for the notebooks)
Download `fraud_oracle.csv` from [Kaggle](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) and put it in `data/raw/`.

### Run the notebooks (optional)
```bash
pip install matplotlib==3.11.2 seaborn==0.13.2 scipy==1.18.1 jupyter pytest==9.2.0
```
Open the notebooks in `notebooks/` and run them in order (01 → 02 → 03). Notebook 03 saves the model files in `app/`.

### Run the tests
```bash
pytest -v
```

### Run the Streamlit app
```bash
cd app
streamlit run app.py
```
Open **http://localhost:8501**.

### Deploy on Streamlit Community Cloud
1. Push the project to GitHub (the `.pkl` files and `app/sample_claims.csv` must be in the repo).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, choose the repo, branch `main` and main file path `app/app.py`.
3. Click **Deploy**. Streamlit installs `app/requirements.txt` automatically.
4. Copy the app link into the "Live App" line at the top of this README.

---

## 📁 Project Structure

```text
fraud-anomaly-detection-workbench/
├── README.md                     # this case study
├── notebooks/
│   ├── 01_data_collection_and_cleaning.ipynb      # steps 1-2: exploration, cleaning, transformation
│   ├── 02_eda.ipynb                               # step 3: EDA and key findings
│   └── 03_feature_selection_and_modelling.ipynb   # steps 4-6: feature selection, models, CV, tuning, review budget
├── data/
│   ├── raw/                      # fraud_oracle.csv (Kaggle file, never edited)
│   └── processed/                # claims_clean.csv, claims_encoded.csv (made by notebook 01)
├── app/
│   ├── app.py                    # Streamlit workbench (step 7: deployment)
│   ├── helpers.py                # build_features(), explain_alert(), score_claims(), review_queue()
│   ├── model.pkl                 # tuned Random Forest
│   ├── scaler.pkl                # StandardScaler
│   ├── iso_forest.pkl            # Isolation Forest
│   ├── settings.pkl              # feature columns, thresholds, test results
│   ├── sample_claims.csv         # test set in Kaggle format (demo for the review queue)
│   └── requirements.txt
├── tests/
│   └── test_helpers.py           # 7 pytest tests
├── images/                       # every chart + app screenshots
├── docs/
│   ├── Case_Study_Report.pdf / .docx
│   ├── Presentation.pptx         # 8 slides, 5 minutes, with speaker notes
│   ├── Evidence_Pack.md          # test output, metrics, screenshots
│   └── Contribution_Statement.md
├── .gitignore
└── LICENSE (MIT)
```

## 📚 Dataset and credits
*Vehicle Insurance Claim Fraud Detection*, Kaggle (shivamb/vehicle-claim-fraud-detection), CC0 Public Domain. Source listed on Kaggle: Oracle.
