# Individual Contribution Statement

**Project:** Fraud Anomaly Detection Workbench
**Programme:** Data Science & ML with Gen AI Internship, Task 4
**Name:** Yugal Poudel
**Date:** 17 December 2026

I completed this project on my own as the sole contributor. I am responsible for every part of it:

1. **Problem definition.** I wrote the business problem from the point of view of an insurance fraud team:
   - the user and the decision (investigate or pay a claim)
   - the success measure (share of checks that are fraud, and share of fraud caught, when only the top 5% of claims are checked)
   - the constraints (simple, explainable, no paid services, no stored personal data)
2. **Data collection, exploration and cleaning (notebook 01).**
   - I chose the Kaggle vehicle insurance claims dataset and explored its structure, types, statistics and the 5.99% fraud rate.
   - I found the hidden missing values (Age = 0, a `'0'` claim date), the misspelled car makes, the contradicting `PolicyType` column and the outliers.
   - I removed the bad row, imputed 16.5 for the missing ages, kept the real older drivers and capped the delay feature.
   - I created `claim_delay_weeks` and encoded the data with label, ordinal and one-hot encoding.
3. **Exploratory data analysis (notebook 02).** I made every chart and computed the fraud rate of each group, the fault × policy pivot table and the correlation heatmap.
   I found the main signals: fault and policy, deductible, address change, a new policy, young drivers and the claim delay.
4. **Feature selection (notebook 03).** I used correlation, chi-square tests, Random Forest importance and domain knowledge to go from 48 to 28 columns.
5. **Model development and tuning (notebook 03).**
   - I trained and compared Logistic Regression, KNN, Naive Bayes, a Decision Tree and a Random Forest, with accuracy, precision, recall, F1, ROC-AUC and PR-AUC.
   - I used 5-fold cross-validation, Grid Search and Randomized Search, and chose the tuned Random Forest.
   - I tested an Isolation Forest and reported honestly that it does not work on this data.
6. **Differentiator: review budget.** I designed the "review budget vs fraud caught" analysis. I chose the High / Medium thresholds from out-of-fold training probabilities,
   so that the test set was not used to pick them.
7. **Streamlit workbench.** I built the two-tab app (check one claim, review queue) and the `helpers.py` functions, including the plain-English explanations.
8. **Testing and evidence.** I wrote the 7 pytest tests, ran all notebooks from top to bottom and collected the results in the Evidence Pack.
9. **Documentation.** I wrote the README, the case study report, the presentation and this statement.

**Tools and help used:**
- Python, pandas, scikit-learn, Streamlit, Jupyter and GitHub.
- I used an AI coding assistant to help draft code and documents. I reviewed, ran and checked everything, and I can explain every line and every number.

Signature: Yugal Poudel
