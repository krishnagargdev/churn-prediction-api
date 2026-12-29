# Customer Churn Prediction API

Predicts whether a telecom customer is likely to leave, and serves the model through a FastAPI endpoint.

**Live demo:** https://churn-prediction-api-aq2m.onrender.com/docs
(The free server sleeps when idle, so the first request can be slow.)

## Data
Telco Customer Churn dataset from Kaggle: 7,043 customers, 26.5% of whom churned.
Month-to-month customers churned at 43%, compared with 3% on two-year contracts.

## Approach
1. Converted `TotalCharges` to numbers, filled 11 blank values with 0 and dropped `customerID`.
2. Held out 20% of the data as a stratified test set.
3. Built a scikit-learn pipeline (scaling and one-hot encoding) to prevent data leakage.
4. Handled class imbalance with class weights.
5. Compared logistic regression with a tuned XGBoost model using 5-fold cross-validation.
6. Explained predictions with SHAP.

## Results

Cross-validation on the training set:

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.804 | 0.521 | 0.632 | 0.845 |
| XGBoost (tuned) | 0.815 | 0.518 | 0.634 | 0.849 |

I chose **logistic regression**: the difference is very small, and it is simpler and easier to explain.

Test set (logistic regression):

| Recall | Precision | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|
| 0.783 | 0.504 | 0.614 | 0.842 | 0.738 |

The model catches about 78% of churners. Roughly half of the customers it flags actually churn, a trade-off that suits cases where losing a customer costs more than a retention offer.

## What drives the predictions

![SHAP summary](images/shap_summary.png)

The strongest features are tenure, monthly charges, total charges, fiber optic internet and month-to-month contract.

![SHAP explanation for one customer](images/shap_customer.png)

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs.

## Example

`POST /predict` for a new customer (tenure of 2 months, month-to-month, fiber optic) returns:

```json
{ "churn_score": 0.856, "will_churn": true }
```

## Limitations
- `churn_score` is not a calibrated probability, because class weights inflate it.
- Tenure, monthly charges and total charges overlap, so individual SHAP effects should not be read as causes. For example, higher monthly charges appear to reduce churn.
- The data is a public sample from one telecom company and may not apply elsewhere.

## Tech stack
Python, pandas, scikit-learn, XGBoost, SHAP, FastAPI
