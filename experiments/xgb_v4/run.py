"""XGBoost v4: xgb_v1 plus the original dataset (data/employee_attrition_hr_2026.csv, 5,000 rows).
Original rows only ever enter training; validation folds and OOF predictions use competition rows only, so
the score is comparable with xgb_v1. Same folds, parameters and early stopping as xgb_v1.

VARIANT selects how the original data is used (xgb_v2 / v3 / v4 differ only in this line):
  'append'    original rows added to each training fold, weight 1
  'weighted'  original rows added with weight ORIG_WEIGHT
  'features'  no rows added; instead, for each column, the attrition rate of that value in the original data
              (smoothed towards the overall rate) and how often the value occurs there
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

VARIANT = 'features'
ORIG_WEIGHT = 10.0
SMOOTHING = 10.0

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']
PARAMS = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', device='cuda',
              learning_rate=0.03, max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
              reg_lambda=1.0, max_cat_to_onehot=8, seed=42)


def original_features(df, orig):
    """Attrition rate of each value in the original data (smoothed) and its count there; NaN if unseen."""
    y = (orig.attrition == 'Yes').astype(float)
    prior = y.mean()
    out = {}
    for c in [c for c in orig.columns if c not in ('employee_id', 'attrition')]:
        g = y.groupby(orig[c]).agg(['sum', 'count'])
        rate = (g['sum'] + SMOOTHING * prior) / (g['count'] + SMOOTHING)
        out[f'orig_rate_{c}'] = df[c].map(rate).astype(float).values
        out[f'orig_count_{c}'] = df[c].map(g['count']).fillna(0).astype(float).values
    return pd.DataFrame(out, index=df.index)


def prepare(df, categories, orig=None):
    X = df.drop(columns=['id', 'employee_id', 'attrition'], errors='ignore')
    if orig is not None:
        X = pd.concat([X, original_features(df, orig)], axis=1)
    X['uses_ai_tools_at_work'] = X.uses_ai_tools_at_work.astype(int)
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


if __name__ == '__main__':
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    orig = pd.read_csv(DATA / "employee_attrition_hr_2026.csv")
    categories = {c: sorted(set(train[c]) | set(test[c]) | set(orig[c])) for c in CATEGORICAL}
    feats = orig if VARIANT == 'features' else None
    X, X_test = prepare(train, categories, feats), prepare(test, categories, feats)
    y = (train.attrition == 'Yes').astype(int).values
    X_orig, y_orig = prepare(orig, categories), (orig.attrition == 'Yes').astype(int).values
    dtest = xgb.DMatrix(X_test, enable_categorical=True)

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    importance = pd.Series(0.0, index=X.columns)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
    for fold, (tr, va) in enumerate(folds):
        X_tr, y_tr, w_tr = X.iloc[tr], y[tr], np.ones(len(tr))
        if VARIANT in ('append', 'weighted'):
            w = ORIG_WEIGHT if VARIANT == 'weighted' else 1.0
            X_tr = pd.concat([X_tr, X_orig], ignore_index=True)
            y_tr = np.concatenate([y_tr, y_orig])
            w_tr = np.concatenate([w_tr, np.full(len(y_orig), w)])
        dtrain = xgb.DMatrix(X_tr, y_tr, weight=w_tr, enable_categorical=True)
        dval = xgb.DMatrix(X.iloc[va], y[va], enable_categorical=True)
        model = xgb.train(PARAMS, dtrain, num_boost_round=10000, evals=[(dval, 'val')],
                          early_stopping_rounds=200, verbose_eval=False)
        best = (0, model.best_iteration + 1)
        oof[va] = model.predict(dval, iteration_range=best)
        test_pred += model.predict(dtest, iteration_range=best) / 5
        importance += pd.Series(model.get_score(importance_type='total_gain')).reindex(X.columns).fillna(0)
        print(f"fold {fold}: AUC {roc_auc_score(y[va], oof[va]):.5f}  best_iter={model.best_iteration}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(OUT / "importance.csv", header=['gain'])
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
