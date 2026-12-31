"""XGBoost v6: xgb_v1 with a pairwise ranking objective (rank:pairwise) instead of log-loss. AUC is the
probability that a random leaver is scored above a random stayer, so the loss compares (leaver, stayer)
pairs directly. Same raw features, folds, tree parameters and early stopping (on validation AUC) as xgb_v1.

PAIRS selects which pairs are compared (xgb_v5 / v6 differ only in this line):
  'all'         pairs are drawn from all training rows (one query group)
  'department'  pairs only within the same department (one query group per department). Scores are then
                comparable only inside a department, so the department effect is added back: a logistic
                regression on [ranking score, department one-hot] is fit on the training rows' own scores.
Scores are not probabilities; they are mapped through a sigmoid only to look like ones (AUC is unaffected).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

PAIRS = 'department'

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']
PARAMS = dict(objective='rank:pairwise', lambdarank_pair_method='mean', lambdarank_num_pair_per_sample=8,
              eval_metric='auc', tree_method='hist', device='cuda',
              learning_rate=0.03, max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
              reg_lambda=1.0, max_cat_to_onehot=8, seed=42)


def prepare(df, categories):
    X = df.drop(columns=['id', 'attrition'], errors='ignore')
    X['uses_ai_tools_at_work'] = X.uses_ai_tools_at_work.astype(int)
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


def groups_of(X):
    """Query group of each row: one group, or the department code."""
    return np.zeros(len(X), int) if PAIRS == 'all' else X.department.cat.codes.values


def dmatrix(X, y=None):
    """XGBoost needs rows sorted by group; returns the matrix and the order used."""
    q = groups_of(X)
    order = np.argsort(q, kind='stable')
    return xgb.DMatrix(X.iloc[order], None if y is None else y[order], qid=q[order], enable_categorical=True), order


def predict(model, X, best):
    d, order = dmatrix(X)
    out = np.empty(len(X))
    out[order] = model.predict(d, iteration_range=best, output_margin=True)
    return out


def department_design(score, X):
    return np.column_stack([score, pd.get_dummies(X.department).values.astype(float)])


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
        dtrain, _ = dmatrix(X.iloc[tr], y[tr])
        dval, _ = dmatrix(X.iloc[va], y[va])
        if PAIRS == 'all':      # XGBoost's GPU ranking AUC overflows on one 140k-row group: use sklearn's
            model = xgb.train({k: v for k, v in PARAMS.items() if k != 'eval_metric'} | {'disable_default_eval_metric': 1}, dtrain, num_boost_round=10000,
                              evals=[(dval, 'val')], early_stopping_rounds=200, verbose_eval=False, maximize=True,
                              custom_metric=lambda p, d: ('auc', roc_auc_score(d.get_label(), p)))
        else:                   # per-department AUC (mean over query groups) for early stopping
            model = xgb.train(PARAMS, dtrain, num_boost_round=10000, evals=[(dval, 'val')],
                              early_stopping_rounds=200, verbose_eval=False)
        best = (0, model.best_iteration + 1)
        s_va, s_te = predict(model, X.iloc[va], best), predict(model, X_test, best)
        if PAIRS == 'department':
            s_tr = predict(model, X.iloc[tr], best)
            calib = LogisticRegression(C=1.0, max_iter=1000).fit(department_design(s_tr, X.iloc[tr]), y[tr])
            s_va = calib.decision_function(department_design(s_va, X.iloc[va]))
            s_te = calib.decision_function(department_design(s_te, X_test))
        oof[va] = 1 / (1 + np.exp(-s_va))
        test_pred += s_te / 5
        importance += pd.Series(model.get_score(importance_type='total_gain')).reindex(X.columns).fillna(0)
        print(f"fold {fold}: AUC {roc_auc_score(y[va], oof[va]):.5f}  best_iter={model.best_iteration}", flush=True)
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': 1 / (1 + np.exp(-test_pred))}).to_csv(OUT / "submission.csv", index=False)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(OUT / "importance.csv", header=['gain'])
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
