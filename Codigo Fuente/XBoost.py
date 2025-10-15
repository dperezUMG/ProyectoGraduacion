# train_propensity.py
import pandas as pd, numpy as np, mlflow
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
import joblib

mlflow.set_experiment("propension")

df = pd.read_parquet("data/training_propensity.parquet")
df = df.sort_values("as_of_date")
X = df.drop(columns=["label","as_of_date"])
y = df["label"].astype(int)

tscv = TimeSeriesSplit(n_splits=4)
aucs, brs = [], []
best_model = None; best_auc = -1

with mlflow.start_run():
    for fold, (tr, te) in enumerate(tscv.split(X)):
        xtr, xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        base = XGBClassifier(
            max_depth=6, n_estimators=300, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )
        # calibración de probabilidades
        model = CalibratedClassifierCV(base, method="isotonic", cv=3).fit(xtr, ytr)
        proba = model.predict_proba(xte)[:,1]
        auc  = roc_auc_score(yte, proba)
        brier = brier_score_loss(yte, proba)
        aucs.append(auc); brs.append(brier)
        if auc > best_auc: best_auc, best_model = auc, model

    mlflow.log_metric("roc_auc_mean", float(np.mean(aucs)))
    mlflow.log_metric("brier_mean", float(np.mean(brs)))
    joblib.dump(best_model, "models/propensity.joblib")
    mlflow.log_artifact("models/propensity.joblib")
