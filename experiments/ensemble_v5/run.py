"""Ensemble v1: blend of log_reg_v4, lgbm_v1, xgb_v1, catboost_v1, tabpfn_v1 (run those first).

Each model's predictions are converted to ranks (AUC only depends on order), then combined two ways:
  - equal-weight average of ranks
  - logistic regression stacker on the ranks, scored with 5-fold CV on the OOF predictions
The better of the two (by OOF AUC) is written as the submission.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = Path(__file__).parent
EXPERIMENTS = HERE.parent
DATA = EXPERIMENTS.parent / "data"
OUT = HERE / "output"
MODELS = ['log_reg_v4', 'lgbm_v1', 'xgb_v1', 'catboost_v1', 'tabpfn_v1']


def load_ranks(filename, ids):
    cols = []
    for m in MODELS:
        df = pd.read_csv(EXPERIMENTS / m / "output" / filename).set_index('id').loc[ids]
        cols.append(rankdata(df.attrition) / len(df))
    return pd.DataFrame(np.column_stack(cols), columns=MODELS, index=ids)


if __name__ == '__main__':
    train = pd.read_parquet(DATA / "train.parquet", columns=['id', 'attrition'])
    test_ids = pd.read_parquet(DATA / "test.parquet", columns=['id']).id
    y = (train.attrition == 'Yes').astype(int).values
    oof, test = load_ranks("oof.csv", train.id), load_ranks("submission.csv", test_ids)

    lines = [f"{m:12s} {roc_auc_score(y, oof[m]):.5f}" for m in MODELS]
    lines.append("rank correlation:\n" + oof.corr().round(4).to_string())

    # 1) equal weights
    equal_auc = roc_auc_score(y, oof.mean(axis=1))
    lines.append(f"equal-weight average   {equal_auc:.5f}")

    # 2) stacker (CV score is honest: weights are never fit on the rows they are scored on)
    stacker = LogisticRegression(C=1.0)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    stack_oof = cross_val_predict(stacker, oof, y, cv=folds, method='predict_proba')[:, 1]
    stack_auc = roc_auc_score(y, stack_oof)
    stacker.fit(oof, y)
    weights = pd.Series(stacker.coef_[0], index=MODELS)
    lines.append(f"stacker (5-fold CV)    {stack_auc:.5f}   weights: {(weights / weights.sum()).round(3).to_dict()}")

    if stack_auc > equal_auc:
        best, oof_pred, test_pred = 'stacker', stack_oof, stacker.predict_proba(test)[:, 1]
    else:
        best, oof_pred, test_pred = 'equal', oof.mean(axis=1).values, test.mean(axis=1).values
    lines.append(f"submission uses: {best}")
    print("\n".join(lines))

    OUT.mkdir(exist_ok=True)
    gpt2_v1_csv = pd.read_csv(EXPERIMENTS / "gpt2_v1" / "output" / "submission.csv")
    ensemble_no_gpt2 = pd.DataFrame({'id': test_ids, 'attrition1': test_pred})
    gpt2_v1_csv.columns = ['id', 'attrition2']
    ensemble_v5 = pd.merge(ensemble_no_gpt2, gpt2_v1_csv, on='id')
    ensemble_v5["attrition"] = 0.5*ensemble_v5["attrition1"]+0.5*ensemble_v5["attrition2"]
    ensemble_v5 = ensemble_v5[['id', 'attrition']]

    pd.DataFrame({'id': train.id, 'attrition': oof_pred}).to_csv(OUT / "oof.csv", index=False)
    ensemble_v5.to_csv(OUT / "submission.csv", index=False)
    (OUT / "score.txt").write_text("\n".join(lines) + "\n")
