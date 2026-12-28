import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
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


def likelihood_features(data, col, target_col, fit_preprocess, model_path):
    if fit_preprocess:
        target_mean = data[target_col].mean()
        stats = data.groupby(col, as_index=False).agg(
            total_sum=(target_col, 'sum'),
            group_size=(target_col, 'size'))
        stats[f'likely_{col}'] = (30.0*target_mean + stats['total_sum'])/(30.0 + stats['group_size'])
        joblib.dump(target_mean, os.path.join(model_path, "target_mean.joblib"))
        joblib.dump(stats, os.path.join(model_path, f"likely_{col}.joblib"))
    else:
        stats = joblib.load(os.path.join(model_path, f"likely_{col}.joblib"))
        target_mean = joblib.load(os.path.join(model_path, "target_mean.joblib"))
    data = pd.merge(data, stats[[col, f'likely_{col}']], on=col, how='left')
    data.loc[data[f'likely_{col}'].isnull(), f'likely_{col}'] = target_mean
    return data, f'likely_{col}'


def engineer_features(data: pd.DataFrame, fit=True, model_path='models/default'):
    # years_since_promotion - split 0 to separate feature
    # Step 1: new binary feature: 0 - if years_since_promotion is 0, 1 - otherwise
    # Step 2: for original years_since_promotion: impute 0 by median
    data['years_since_promotion_binary'] = 0
    data.loc[data['years_since_promotion']>0, 'years_since_promotion_binary'] = 1

    if fit:
        median = data.loc[data['years_since_promotion']>0, 'years_since_promotion'].median()
        joblib.dump(median, os.path.join(model_path, "median_years_since_promotion.joblib"))
        data.loc[data['years_since_promotion']==0, 'years_since_promotion'] = median
    else:
        median = joblib.load(os.path.join(model_path, "median_years_since_promotion.joblib"))
        data.loc[data['years_since_promotion']==0, 'years_since_promotion'] = median

    # num_prior_companies - split to two features
    # Step 1: low_num_prior_companies - num_prior_companies < 4 - impute high values by median
    # Step 2: high_num_prior_companies - num_prior_companies >=4 - impute low values by median

    data["low_num_prior_companies"] = data["num_prior_companies"]
    data["high_num_prior_companies"] = data["num_prior_companies"]

    if fit:
        median_low = data.loc[data['num_prior_companies']<4, "num_prior_companies"].median()
        median_high = data.loc[data['num_prior_companies']>=4, "num_prior_companies"].median()
        joblib.dump(median_low, os.path.join(model_path, "median_low_num_prior_companies.joblib"))
        joblib.dump(median_high, os.path.join(model_path, "median_high_num_prior_companies.joblib"))
        data.loc[data['num_prior_companies']>=4, "low_num_prior_companies"] = median_low
        data.loc[data['num_prior_companies']<4, "high_num_prior_companies"] = median_high
    else:
        median_low = joblib.load(os.path.join(model_path, "median_low_num_prior_companies.joblib"))
        median_high = joblib.load(os.path.join(model_path, "median_high_num_prior_companies.joblib"))
        data.loc[data['num_prior_companies']>=4, "low_num_prior_companies"] = median_low
        data.loc[data['num_prior_companies']<4, "high_num_prior_companies"] = median_high

    data['burnout_engagement_ratio'] = data['burnout_score'] / (1.0 + data['engagement_score'])
    data['last_review_engagement_ratio'] = data['last_review_score'] / (1.0 + data['engagement_score'])

    feats = ['years_since_promotion_binary', 'low_num_prior_companies', 'high_num_prior_companies',
             'burnout_engagement_ratio', 'last_review_engagement_ratio']

    return data, feats

def preprocessing(data, fit_preprocess=True, return_target=True, model_path='models/default'):
    # initial list of features

    feat_cols = ['age', 'job_level', 'monthly_income', 'stock_option_level',
                'salary_hike_pct', 'years_at_company', 'total_working_years',
                'years_since_promotion', 'num_prior_companies', 'commute_minutes',
                'overtime_hours_per_week', 'business_travel_days_per_year', 'training_hours',
                'manager_support_score', 'burnout_score', 'engagement_score',
                'work_life_balance_score', 'performance_rating', 'last_review_score',
                'perceived_ai_job_risk', 'uses_ai_tools_at_work']

    # feat_cols = ['age', 'job_level', 'monthly_income', 'stock_option_level',
    #    'salary_hike_pct', 'years_at_company', 'total_working_years',
    #    'years_since_promotion', 'num_prior_companies', 'commute_minutes',
    #    'overtime_hours_per_week', 'business_travel_days_per_year',
    #    'training_hours', 'manager_support_score', 'burnout_score',
    #    'engagement_score', 'work_life_balance_score', 'performance_rating',
    #    'last_review_score', 'perceived_ai_job_risk']
    

    target_col = 'attrition'
    unused_cols = ['department', 'job_role', 'gender', 'marital_status', 'work_mode']

    if return_target:
        data[target_col] = data[target_col].map({"No": 0, "Yes": 1})

    for col in ['department', 'job_role', 'stock_option_level', 'years_at_company', 'total_working_years', 'num_prior_companies', 'performance_rating']:
        data, feat = likelihood_features(data, col, target_col, fit_preprocess, model_path)
        feat_cols += [feat]

    # one-hot encoding    
    categorical_onehot_cols = ['gender', 'marital_status', 'work_mode',
                               'education_level']
    for col in categorical_onehot_cols:
        data, one_hot_cols = one_hot(data, col, True, model_path)
        feat_cols = [x for x in feat_cols if x != col]
        feat_cols.extend(one_hot_cols)

    # log transform
    log_transform_cols = ["age", "monthly_income", "years_since_promotion", 
                          "burnout_score", "overtime_hours_per_week", 
                          "business_travel_days_per_year"]

    for col in log_transform_cols:
        data[col] = np.log1p(data[col])

    # inverse log transform

    # max_val should be the same for train and test - write a code that does that
    # inverse_log_transform_cols = ["manager_support_score", "engagement_score", "last_review_score"]
    # for col in inverse_log_transform_cols:
    #     if fit_preprocess:
    #         max_val = data[col].max()
    #         joblib.dump(max_val, os.path.join(model_path, f"max_val_{col}.joblib"))
    #     else:
    #         max_val = joblib.load(os.path.join(model_path, f"max_val_{col}.joblib"))
    #     data[col] = np.log1p(max_val-data[col])

    data, feats = engineer_features(data=data, fit=fit_preprocess, model_path=model_path)
    feat_cols += feats

    x = data[feat_cols]
    if return_target:
        y = data[target_col].values  
        return x, y
    else:
        return x

