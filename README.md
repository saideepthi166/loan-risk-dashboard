# Loan Applicant Risk Dashboard
Python · Plotly Dash · scikit-learn

1. Put the Kaggle "Loan Eligibility Prediction" CSV at `data/loan_data.csv`
   (without it, a synthetic dataset with the same schema is used).
2. `pip install -r requirements.txt`
3. `python app.py`  ->  http://127.0.0.1:8050

IMPORTANT: Loan_Status is APPROVAL status, not default. "Predicted risk" = probability
that an application is REJECTED; it does not predict later default of approved borrowers.
