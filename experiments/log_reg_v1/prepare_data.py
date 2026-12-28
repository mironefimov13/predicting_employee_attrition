import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
import joblib
import os


def get_train():
    train = pd.read_parquet("../../data/train.parquet")
    return train


def get_test():
    test = pd.read_parquet("../../data/test.parquet")
    return test


def one_hot(data, col, fit_preprocess, model_path):
    data[col] = data[col].str.replace(r"[^a-zA-Z0-9]", "", regex=True)
    if fit_preprocess:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        encoded_array = encoder.fit_transform(data[[col]])
        joblib.dump(encoder, os.path.join(model_path, f"one_hot_{col}.joblib"))
    else:
        encoder = joblib.load(os.path.join(model_path, f"one_hot_{col}.joblib"))
        encoded_array = encoder.transform(data[[col]])
    # del data[col]
    # concatenate one-hot encoded columns with the data and return names 
    encoded_data = pd.DataFrame(
        encoded_array, 
        columns=encoder.get_feature_names_out([col]),
        index=data.index
    )
    one_hot_cols = encoded_data.columns
    data = pd.concat([data.drop(columns=[col]), encoded_data], axis=1)
    return data, one_hot_cols


def preprocessing(data, fit_preprocess=True, return_target=True, model_path='models/default'):
    # initial list of features
    feat_cols = ['age', 'job_level', 'monthly_income', 'stock_option_level',
                'salary_hike_pct', 'years_at_company', 'total_working_years',
                'years_since_promotion', 'num_prior_companies', 'commute_minutes',
                'overtime_hours_per_week', 'business_travel_days_per_year', 'training_hours',
                'manager_support_score', 'burnout_score', 'engagement_score',
                'work_life_balance_score', 'performance_rating', 'last_review_score',
                'perceived_ai_job_risk', 'gender', 'marital_status',
                'work_mode', 'uses_ai_tools_at_work']

    target_col = 'attrition'
    unused_cols = ['department', 'job_role']

    # one-hot encoding
    categorical_onehot_cols = ['gender', 'marital_status', 'work_mode',
                            'education_level']
    for col in categorical_onehot_cols:
        data, one_hot_cols = one_hot(data, col, True, model_path)
        print(one_hot_cols)
        feat_cols = [x for x in feat_cols if x != col]
        feat_cols.extend(one_hot_cols)

    # log transform
    log_transform_cols = ["age", "monthly_income", "years_since_promotion", 
                        "burnout_score", "overtime_hours_per_week", 
                        "business_travel_days_per_year"]

    for col in log_transform_cols:
        data[col] = np.log1p(data[col])

    # inverse log transform
    inverse_log_transform_cols = ["manager_support_score", "engagement_score", "last_review_score"]
    for col in inverse_log_transform_cols:
        max_val = data[col].max()
        data[col] = np.log1p(max_val-data[col])

    x = data[feat_cols]
    if return_target:
        y = data[target_col].map({"No": 0, "Yes": 1})  
        return x, y
    else:
        return x

