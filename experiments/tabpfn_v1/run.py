"""TabPFN v1: v3.5-fast checkpoint, raw features, the full training fold as context.
5-fold CV with one fold per GPU (needs 5 GPUs with ~25 GB each; takes ~10 minutes)."""
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"
GPUS = [0, 1, 2, 3, 4]
BATCH = 50_000  # prediction batch size


def load():
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    y = (train.attrition == 'Yes').astype(int).values
    X = train.drop(columns=['id', 'attrition'])  # TabPFN handles categoricals itself
    X_test = test.drop(columns=['id'])
    return train.id, test.id, X, X_test, y


def run_fold(fold):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(GPUS[fold])
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    _, _, X, X_test, y = load()
    tr, va = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))[fold]
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5_FAST, device='cuda', fit_mode='fit_with_cache',  # cache context once, predict fast
        ignore_pretraining_limits=True, random_state=fold)
    model.fit(X.iloc[tr], y[tr])

    def predict(df):
        return np.concatenate([model.predict_proba(df.iloc[i:i + BATCH])[:, 1] for i in range(0, len(df), BATCH)])

    p_val = predict(X.iloc[va])
    print(f"fold {fold}: AUC {roc_auc_score(y[va], p_val):.5f}", flush=True)
    return va, p_val, predict(X_test)


if __name__ == '__main__':
    train_id, test_id, _, _, y = load()
    with get_context('spawn').Pool(len(GPUS)) as pool:
        results = pool.map(run_fold, range(5))

    oof = np.zeros(len(train_id))
    test_pred = np.zeros(len(test_id))
    for va, p_val, p_test in results:
        oof[va] = p_val
        test_pred += p_test / 5
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train_id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test_id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
