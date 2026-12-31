"""Random forest v1: raw features (categoricals as integer codes), deep trees, 5-fold CV (same folds as xgb_v1).

Trees are grown without a depth limit and regularised by min_samples_leaf instead; each split looks at
half the columns (max_features=0.5, 13 of 27), more than the sklearn default of sqrt(27) = 5."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']


def make_model():
    return RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=20, max_features=0.5,
                                  n_jobs=-1, random_state=42)


def prepare(df, categories):
    X = df.drop(columns=['id', 'attrition'], errors='ignore')
    X['uses_ai_tools_at_work'] = X.uses_ai_tools_at_work.astype(int)
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=categories[c]).codes
    return X.astype(np.float32)


if __name__ == '__main__':
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    categories = {c: sorted(set(train[c]) | set(test[c])) for c in CATEGORICAL}
    X, X_test = prepare(train, categories), prepare(test, categories)
    y = (train.attrition == 'Yes').astype(int).values

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    importance = pd.Series(0.0, index=X.columns)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
    for fold, (tr, va) in enumerate(folds):
        model = make_model().fit(X.iloc[tr], y[tr])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / 5
        importance += pd.Series(model.feature_importances_, index=X.columns)
        print(f"fold {fold}: AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(OUT / "importance.csv", header=['importance'])
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
