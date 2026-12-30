"""CatBoost v1: raw features, categoricals encoded by CatBoost (ordered target statistics), GPU, 5-fold CV."""
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode']
PARAMS = dict(loss_function='Logloss', eval_metric='AUC', iterations=20000, learning_rate=0.05, depth=6,
              l2_leaf_reg=3.0, border_count=254, od_type='Iter', od_wait=300, random_seed=42,
              task_type='GPU', devices='0', verbose=0)


def prepare(df):
    X = df.drop(columns=['id', 'attrition'], errors='ignore')
    X['uses_ai_tools_at_work'] = X.uses_ai_tools_at_work.astype(int)
    return X


if __name__ == '__main__':
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    X, X_test = prepare(train), prepare(test)
    y = (train.attrition == 'Yes').astype(int).values
    test_pool = Pool(X_test, cat_features=CATEGORICAL)

    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    importance = pd.Series(0.0, index=X.columns)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
    for fold, (tr, va) in enumerate(folds):
        val_pool = Pool(X.iloc[va], y[va], cat_features=CATEGORICAL)
        model = CatBoostClassifier(**PARAMS)
        model.fit(Pool(X.iloc[tr], y[tr], cat_features=CATEGORICAL), eval_set=val_pool, use_best_model=True)
        oof[va] = model.predict_proba(val_pool)[:, 1]
        test_pred += model.predict_proba(test_pool)[:, 1] / 5
        importance += model.get_feature_importance()
        print(f"fold {fold}: AUC {roc_auc_score(y[va], oof[va]):.5f}  best_iter={model.get_best_iteration()}")
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (importance / importance.sum()).sort_values(ascending=False).to_csv(OUT / "importance.csv", header=['importance'])
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
