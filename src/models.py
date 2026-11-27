"""Step 2 - train and compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.

Exports: MODELS, TEST_P (hold-out risk), YTE, ROC, AUC, IMP (feature importance), RULES (tree text).
Also adds an out-of-fold column `risk_<model>` to df, so every applicant's displayed risk comes from
a model that did not train on that applicant.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .data import CAT, NUM_ALL, X, df, y

MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]


def make(name):
    est = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }[name]
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                             ("n", StandardScaler(), NUM_ALL)])
    return Pipeline([("pre", pre), ("m", est)])


Xtr, Xte, ytr, YTE = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
_cv = StratifiedKFold(5, shuffle=True, random_state=42)
TEST_P, ROC, AUC, IMP, RULES = {}, {}, {}, {}, ""

for name in MODELS:
    pipe = make(name).fit(Xtr, ytr)
    TEST_P[name] = pipe.predict_proba(Xte)[:, 1]
    ROC[name] = roc_curve(YTE, TEST_P[name])[:2]
    AUC[name] = roc_auc_score(YTE, TEST_P[name])
    df[f"risk_{name}"] = cross_val_predict(make(name), X, y, cv=_cv, method="predict_proba")[:, 1]

    feats = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
    est = pipe.named_steps["m"]
    raw = np.abs(est.coef_[0]) if name == "Logistic Regression" else est.feature_importances_
    IMP[name] = pd.Series(100 * raw / raw.sum(), index=feats).sort_values(ascending=False)
    if name == "Decision Tree":
        RULES = export_text(est, feature_names=feats, max_depth=4)
