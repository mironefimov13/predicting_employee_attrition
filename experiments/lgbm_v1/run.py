"""LightGBM v1: raw features, native categorical handling, 5-fold CV with early stopping."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']
PARAMS = dict(objective='binary', metric='auc', learning_rate=0.03, num_leaves=63, min_child_samples=100,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              n_jobs=48, seed=42, verbose=-1)


def prepare(df, categories):
    X = df.drop(columns=['id', 'attrition'], errors='ignore')
    X['uses_ai_tools_at_work'] = X.uses_ai_tools_at_work.astype(int)
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X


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
        model = lgb.train(PARAMS, lgb.Dataset(X.iloc[tr], y[tr]), num_boost_round=10000,
                          valid_sets=[lgb.Dataset(X.iloc[va], y[va])],
                          callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[va] = model.predict(X.iloc[va], num_iteration=model.best_iteration)
        test_pred += model.predict(X_test, num_iteration=model.best_iteration) / 5
        importance += model.feature_importance('gain')
        print(f"fold {fold}: AUC {roc_auc_score(y[va], oof[va]):.5f}  best_iter={model.best_iteration}")
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(OUT / "importance.csv", header=['gain'])
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
