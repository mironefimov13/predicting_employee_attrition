"""Logistic regression v5: v4 (splines on numeric features, one-hot categoricals, a separate model
for each side of the base feature burnout - engagement > -1.2) plus likelihood features.

Likelihood features are smoothed target means per category, as in prepare_data.likelihood_features:
(30 * global_mean + group_sum) / (30 + group_size). sklearn's TargetEncoder computes the same value
(smooth=30) and cross-fits it on the training rows, so a row's own target never enters its encoding.
They are fit per CV fold and per segment, inside the pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler, TargetEncoder

HERE = Path(__file__).parent
DATA = HERE.parent.parent / "data"
OUT = HERE / "output"

CATEGORICAL = ['gender', 'marital_status', 'education_level', 'department', 'job_role', 'work_mode',
               'job_level', 'stock_option_level', 'performance_rating', 'num_prior_companies']
NUMERIC = ['age', 'monthly_income', 'salary_hike_pct', 'years_at_company', 'total_working_years',
           'years_since_promotion', 'commute_minutes', 'overtime_hours_per_week', 'business_travel_days_per_year',
           'training_hours', 'manager_support_score', 'burnout_score', 'engagement_score',
           'work_life_balance_score', 'last_review_score', 'perceived_ai_job_risk',
           'burn_minus_eng', 'wellbeing', 'overtime_x_burnout']
# Same columns as prepare_data.preprocessing.
LIKELIHOOD = ['department', 'job_role', 'stock_option_level', 'years_at_company', 'total_working_years',
              'num_prior_companies', 'performance_rating']
LIKELIHOOD_SMOOTHING = 30.0


def add_features(df):
    df = df.copy()
    for c in LIKELIHOOD:
        df[f'{c}_raw'] = df[c]
    df['burn_minus_eng'] = df.burnout_score - df.engagement_score
    df['wellbeing'] = df.engagement_score + df.manager_support_score + df.work_life_balance_score - df.burnout_score
    df['overtime_x_burnout'] = df.overtime_hours_per_week * df.burnout_score
    df['num_prior_companies'] = df.num_prior_companies.clip(upper=6)
    df['segment'] = (df.burn_minus_eng > -1.2).astype(int)
    return df


def make_model():
    prep = make_column_transformer(
        (OneHotEncoder(handle_unknown='ignore'), CATEGORICAL),
        (make_pipeline(SplineTransformer(n_knots=8, knots='quantile', extrapolation='constant'), StandardScaler()),
         NUMERIC),
        ('passthrough', ['uses_ai_tools_at_work']),
        (make_pipeline(TargetEncoder(target_type='binary', smooth=LIKELIHOOD_SMOOTHING, cv=5, shuffle=True,
                                     random_state=42), StandardScaler()),
         [f'{c}_raw' for c in LIKELIHOOD]),
    )
    return make_pipeline(prep, LogisticRegression(C=1.0, max_iter=3000))


def fit_predict(train_df, y_train, predict_dfs):
    """Fit one model per segment; return predictions for each frame in predict_dfs."""
    preds = [np.zeros(len(df)) for df in predict_dfs]
    for seg in (0, 1):
        m = train_df.segment.values == seg
        model = make_model().fit(train_df[m], y_train[m])
        for p, df in zip(preds, predict_dfs):
            s = df.segment.values == seg
            p[s] = model.predict_proba(df[s])[:, 1]
    return preds


def run_fold(train, y, test, train_idx, val_idx):
    p_val, p_test = fit_predict(train.iloc[train_idx], y[train_idx], [train.iloc[val_idx], test])
    return val_idx, p_val, p_test


if __name__ == '__main__':
    train = add_features(pd.read_parquet(DATA / "train.parquet"))
    test = add_features(pd.read_parquet(DATA / "test.parquet"))
    y = (train.attrition == 'Yes').astype(int).values

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train, y)
    results = Parallel(n_jobs=5)(delayed(run_fold)(train, y, test, tr, va) for tr, va in folds)

    oof = np.zeros(len(train))
    test_pred = np.zeros(len(test))
    for fold, (val_idx, p_val, p_test) in enumerate(results):
        oof[val_idx] = p_val
        test_pred += p_test / 5
        print(f"fold {fold}: AUC {roc_auc_score(y[val_idx], p_val):.5f}")
    auc = roc_auc_score(y, oof)
    print(f"OOF AUC: {auc:.5f}")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({'id': train.id, 'attrition': oof}).to_csv(OUT / "oof.csv", index=False)
    pd.DataFrame({'id': test.id, 'attrition': test_pred}).to_csv(OUT / "submission.csv", index=False)
    (OUT / "score.txt").write_text(f"{auc:.6f}\n")
