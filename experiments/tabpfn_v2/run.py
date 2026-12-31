"""TabPFN v2: tabpfn_v1 (v3.5-fast checkpoint, full training fold as context) plus engineered features that
TabPFN may not find on its own with this much context:
- log_reg_v5's composites: burn_minus_eng, wellbeing, overtime_x_burnout, and the segment flag
  burn_minus_eng > -1.2
- target encodings of log_reg_v5's likelihood columns (sklearn TargetEncoder, smooth=30), fit inside each
  CV fold on its training rows only and cross-fitted there, so a row's own label never enters its encoding
- four floor / cap flags found in the EDA (see features.py): new-hire cluster size, no promotion despite
  tenure, review score at its cap of 10, burnout at its floor of 1
Same folds and seeds as tabpfn_v1. Folds run on GPUS, as many at once as there are GPUs.
"""
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"
GPUS = [5, 6, 7]
BATCH = 50_000  # prediction batch size

LIKELIHOOD = ['department', 'job_role', 'stock_option_level', 'years_at_company', 'total_working_years',
              'num_prior_companies', 'performance_rating']
LIKELIHOOD_SMOOTHING = 30.0


def add_features(df):
    d = df.drop(columns=['id', 'attrition'], errors='ignore').copy()
    d['burn_minus_eng'] = d.burnout_score - d.engagement_score
    d['wellbeing'] = d.engagement_score + d.manager_support_score + d.work_life_balance_score - d.burnout_score
    d['overtime_x_burnout'] = d.overtime_hours_per_week * d.burnout_score
    d['segment'] = (d.burn_minus_eng > -1.2).astype(int)
    d['f_new_hire_cluster'] = ((d.years_at_company == 0).astype(int) + (d.years_since_promotion == 0)
                               + (d.total_working_years <= 1) + (d.age == 21))
    d['f_ysp_zero_tenured'] = ((d.years_since_promotion == 0) & (d.years_at_company > 0)).astype(int)
    d['f_review_cap'] = (d.last_review_score == 10).astype(int)
    d['f_burn_floor'] = (d.burnout_score == 1).astype(int)
    return d


def load():
    train = pd.read_parquet(DATA / "train.parquet")
    test = pd.read_parquet(DATA / "test.parquet")
    y = (train.attrition == 'Yes').astype(int).values
    return train.id, test.id, add_features(train), add_features(test), y


def with_target_encoding(X_tr, y_tr, others, seed):
    enc = TargetEncoder(target_type='binary', smooth=LIKELIHOOD_SMOOTHING, cv=5, shuffle=True, random_state=seed)
    names = [f'te_{c}' for c in LIKELIHOOD]
    tr = X_tr.assign(**dict(zip(names, enc.fit_transform(X_tr[LIKELIHOOD], y_tr).T)))
    return tr, [o.assign(**dict(zip(names, enc.transform(o[LIKELIHOOD]).T))) for o in others]


def run_fold(fold, gpu):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    _, _, X, X_test, y = load()
    tr, va = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))[fold]
    X_tr, (X_va, X_te) = with_target_encoding(X.iloc[tr], y[tr], [X.iloc[va], X_test], seed=42)
    model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5_FAST, device='cuda', fit_mode='fit_with_cache',  # cache context once, predict fast
        ignore_pretraining_limits=True, random_state=fold)
    model.fit(X_tr, y[tr])

    def predict(df):
        return np.concatenate([model.predict_proba(df.iloc[i:i + BATCH])[:, 1] for i in range(0, len(df), BATCH)])

    p_val = predict(X_va)
    print(f"fold {fold}: AUC {roc_auc_score(y[va], p_val):.5f}  ({X_tr.shape[1]} features)", flush=True)
    return va, p_val, predict(X_te)


def run_fold_args(args):
    fold, gpu = args
    return run_fold(fold, gpu)


if __name__ == '__main__':
    import sys
    train_id, test_id, _, _, y = load()
    folds = [int(sys.argv[1])] if len(sys.argv) > 1 else list(range(5))   # python run.py 0  -> fold 0 only
    results = []
    for start in range(0, len(folds), len(GPUS)):                         # one round per len(GPUS) folds
        batch = [(f, GPUS[i]) for i, f in enumerate(folds[start:start + len(GPUS)])]
        with get_context('spawn').Pool(len(batch)) as pool:
            results += pool.map(run_fold_args, batch)
    if len(folds) < 5:
        sys.exit(0)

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
