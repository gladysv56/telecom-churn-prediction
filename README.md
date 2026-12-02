# Customer Churn Prediction · Interconnect (Telecom)

Binary classifier that flags telecom customers likely to cancel their contract, so the marketing team can offer them promotions in time.
Final project of the TripleTen Data Science Bootcamp. The notebook is written in Spanish.

## Results (held-out test set, 20%)

| Model | AUC-ROC | Recall | Precision |
|---|---|---|---|
| Logistic regression | 0.848 | 0.794 | 0.508 |
| Random forest | 0.859 | 0.773 | 0.560 |
| **LightGBM (selected)** | **0.866** | **0.813** | **0.534** |

At a 0.5 threshold, the selected model flags 40% of customers (569 of 1,409) and captures 81% of those who actually leave (304 of 374). Among flagged customers, 53% really churn, versus 26.5% in the overall base.

## Approach

1. Joined four tables (`contract`, `personal`, `internet`, `phone`) on `customerID` with a left join; nulls from the join mean "service not contracted".
2. Built the target from `EndDate` (churn = 1 if the customer has an end date) and a tenure feature: days from the contract start to a common cut-off date (2020-02-01) for every customer, so `EndDate` is never used as a feature. `TotalCharges` is excluded because it accumulates charges until the cancellation and would not be available at prediction time.
3. One-hot encoding for categorical variables, scaling for linear models, stratified train/test split before any balancing.
4. Baselines without balancing, then class weights for the imbalance (about 26.5% churn) and grid search with stratified 5-fold cross-validation.
5. Single evaluation on the test set, plus a business interpretation of recall and precision.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, LightGBM, Matplotlib, Seaborn.

## How to run

```bash
pip install -r requirements.txt
```

The dataset was provided by TripleTen and is not included. Place the four CSV files (`contract.csv`, `personal.csv`, `internet.csv`, `phone.csv`) in a `final_provider/` folder next to the notebook, then open `churn_prediction_interconnect.ipynb` with Jupyter.
