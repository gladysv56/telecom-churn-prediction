# Telecom Customer Churn Prediction

[🇪🇸 Leer en español](README.es.md)

Machine learning project (TripleTen Data Science bootcamp) for **Interconnect**, a telecom operator that wants to identify customers likely to cancel so that marketing can offer them promotions before they leave.

**Result:** LightGBM with class weights reaches **AUC-ROC 0.866** and **Recall 0.813** on a held-out test set. Targeting only the customers the model flags (40% of the base) reaches 81% of those who actually churn.

## Goal

Predict whether a customer will cancel (yes/no). Main metric: **AUC-ROC**; additional metric: **Recall** (missing a customer who leaves is costlier than offering a promotion to one who stays).

## Data

Four tables joined by `customerID` (7,043 customers, 26.5% churn), included in `data/`:

- `contract.csv`: contract type, billing, payment method, charges, start and end dates.
- `personal.csv`: demographics.
- `internet.csv`: internet services (fiber/DSL, security, backup, streaming, etc.).
- `phone.csv`: phone service (multiple lines).

The data comes from the TripleTen bootcamp project.

## Approach

1. **Join** the tables starting from `contract` (left join). Nulls created by the join mean *the customer does not have that service*, so they are filled with `"No"` rather than treated as missing data.
2. **Target:** there is no churn column. It is derived from `EndDate`: a date means the customer left (1); `"No"` means still active (0).
3. **Tenure:** days from `BeginDate` to the cutoff date (2020-02-01, the last date in the data), with the same rule for every customer. `EndDate` is never used to build features, since it contains the answer.
4. **Leakage control:** `TotalCharges` is excluded because it accumulates charges up to the cancellation, so it would not be available at prediction time.
5. **Preprocessing:** one-hot encoding of categorical variables; scaling inside the pipeline for linear models.
6. **Split:** 80/20 stratified; the test set is used once, at the end.
7. **Models:** Logistic Regression, Random Forest and LightGBM, first without balancing, then with class weights, then tuned with `GridSearchCV` and stratified 5-fold cross-validation.

## Results

Cross-validated results on the training set:

| Stage | Model | AUC-ROC | Recall |
|---|---|---|---|
| Baseline | Logistic Regression | 0.831 | 0.518 |
| Baseline | Random Forest | 0.829 | 0.493 |
| Class weights | Logistic Regression | 0.830 | 0.793 |
| Class weights | Random Forest | 0.845 | 0.765 |
| Tuned + weights | Logistic Regression | 0.831 | 0.792 |
| Tuned + weights | Random Forest | 0.846 | 0.766 |
| Tuned + weights | **LightGBM** | **0.855** | **0.827** |

Tuned models on the held-out test set (decision threshold 0.5). Each model is evaluated once; LightGBM was chosen beforehand using cross-validation:

| Model | AUC-ROC | Recall | Precision |
|---|---|---|---|
| Logistic Regression | 0.848 | 0.794 | 0.508 |
| Random Forest | 0.859 | 0.773 | 0.560 |
| **LightGBM (selected)** | **0.866** | **0.813** | **0.534** |

**What this means for the business:** of 1,409 test customers, the model flags 569 (40%) and catches 304 of the 374 who actually leave (81%). Among the flagged customers the real churn rate is 53%, double the 26.5% of the whole base. The cost is that about 47 of every 100 flagged customers would have stayed anyway. The threshold can be adjusted depending on the cost of a promotion versus the cost of losing a customer.

Most influential variables: contract type (about 43% combining one- and two-year contracts), tenure (26%), fiber optic internet and payment by electronic check. Importance shows what the model uses, not what causes churn.

## Limitations

- Evaluated on a single 20% test partition.
- Tenure is measured to a fixed cutoff date, the same for all customers.
- The 0.5 decision threshold was not tuned.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, seaborn, matplotlib. Jupyter Notebook.

## Repository contents

- `churn_prediction_interconnect.ipynb`: full analysis, models and business report (written in Spanish).
- `data/`: the four CSV files.
- `requirements.txt`: dependencies (`pip install -r requirements.txt`). The notebook runs in about a minute from the repository root.

## Author

Gladys Vanesa M. G. — [LinkedIn](https://www.linkedin.com/in/gladysvanesamg) · [GitHub](https://github.com/gladysv56)
