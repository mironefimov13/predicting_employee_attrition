"""XGBoost v1: raw features, native categorical handling, GPU hist, 5-fold CV with early stopping."""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']
PARAMS = dict(objective='binary:logistic', eval_metric='auc', tree_method='hist', device='cuda',
              learning_rate=0.03, max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
              reg_lambda=1.0, max_cat_to_onehot=8, seed=42)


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
    dtest = xgb.DMatrix(X_test, enable_categorical=True)

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    importance = pd.Series(0.0, index=X.columns)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
    for fold, (tr, va) in enumerate(folds):
        dtrain = xgb.DMatrix(X.iloc[tr], y[tr], enable_categorical=True)
        dval = xgb.DMatrix(X.iloc[va], y[va], enable_categorical=True)
        model = xgb.train(PARAMS, dtrain, num_boost_round=10000, evals=[(dval, 'val')],
                          early_stopping_rounds=200, verbose_eval=False)
        best = (0, model.best_iteration + 1)
        oof[va] = model.predict(dval, iteration_range=best)
        test_pred += model.predict(dtest, iteration_range=best) / 5
        importance += pd.Series(model.get_score(importance_type='total_gain')).reindex(X.columns).fillna(0)
        print(f"fold {fold}: AUC {roc_auc_score(y[va], oof[va]):.5f}  best_iter={model.best_iteration}")
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(OUT / "importance.csv", header=['gain'])
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
