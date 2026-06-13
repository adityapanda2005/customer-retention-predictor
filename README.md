# 📉 Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer
will **churn** (cancel their subscription), trained on the public
[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
dataset (7,043 customers, 19 features).

It covers the full ML lifecycle: data cleaning → preprocessing pipeline →
model comparison → evaluation → an interactive web app you can deploy for a
live demo link.

**🔗 Live demo:** _add your deployed URL here once you publish it (see below)_

---

## Results

Three models were trained inside a leak-proof scikit-learn `Pipeline` and
compared on a held-out 20% test set (stratified). Best model selected by
ROC-AUC.

| Model | ROC-AUC | Accuracy | F1 (churn) |
|---|---|---|---|
| Logistic Regression | 0.842 | 0.738 | 0.614 |
| Random Forest | 0.835 | 0.776 | 0.606 |
| **Gradient Boosting (selected)** | **0.843** | **0.803** | 0.581 |

Held-out classification report for the selected model:

```
              precision    recall  f1-score   support
      Stayed       0.84      0.91      0.87      1035
     Churned       0.67      0.52      0.58       374
    accuracy                           0.80      1409
```

![Confusion Matrix](reports/confusion_matrix.png)
![ROC Curve](reports/roc_curve.png)

**Key finding:** the highest-churn segment is short-tenure, month-to-month
customers paying by electronic check — a textbook retention target.

---

## Project structure

```
churn-prediction/
├── app.py                  # Streamlit web app (the live demo)
├── data.csv                # IBM Telco Customer Churn dataset
├── requirements.txt
├── src/
│   ├── preprocess.py       # cleaning, encoding, train/test split
│   └── train.py            # trains + compares models, saves best
├── models/
│   └── churn_model.joblib  # serialized preprocessing + model pipeline
└── reports/
    ├── metrics.json
    ├── classification_report.txt
    ├── confusion_matrix.png
    └── roc_curve.png
```

---

## Run it locally

```bash
pip install -r requirements.txt

# (Re)train the model — writes models/ and reports/
python -m src.train

# Launch the web app
streamlit run app.py
```

---

## Deploy a live link (free)

### Option A — Streamlit Community Cloud (easiest)
1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
3. Click **New app**, pick this repo, set the main file to `app.py`, deploy.
4. You get a public URL like `https://your-app.streamlit.app` — paste it at the
   top of this README and into your resume/portfolio.

### Option B — Hugging Face Spaces
1. Create a new Space → choose the **Streamlit** SDK.
2. Upload these files (or link the GitHub repo).
3. The Space builds automatically and gives you a public link.

---

## Tech stack
Python · scikit-learn · pandas · NumPy · Streamlit · matplotlib · joblib

## What I'd improve next
- Hyperparameter tuning with cross-validated grid search
- SHAP values for per-prediction explainability
- Threshold tuning to raise churn recall (currently 0.52)

---

*Educational project. Predictions reflect patterns in a public dataset and are
not advice about real customers.*
