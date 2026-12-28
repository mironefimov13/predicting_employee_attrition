from models.log_reg_v2.prepare_data import *
import os
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

model_path = "models/log_reg_v2/cv"
os.makedirs(model_path, exist_ok=True)

train = get_train()
target_col = 'attrition'

test = get_test()

base_model = LogisticRegression(max_iter=10000, fit_intercept=True)
base_scaler = StandardScaler().set_output(transform="pandas")


folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_target = np.zeros(len(train))
oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))
for fold, (train_idx, val_idx) in enumerate(folds.split(train, train[[target_col]])):
    train_cv = train.iloc[train_idx]
    val_cv = train.iloc[val_idx]

    model_path_cv = model_path + f'/fold{fold}'
    os.makedirs(model_path_cv, exist_ok=True)

    x_train_cv, y_train_cv = preprocessing(train_cv, fit_preprocess=True, return_target=True, model_path=model_path_cv)
    x_val_cv, y_val_cv = preprocessing(val_cv, fit_preprocess=False, return_target=True, model_path=model_path_cv)
    x_test = preprocessing(test, fit_preprocess=False, return_target=False, model_path=model_path_cv)

    print(f"x_train_cv, fold {fold}")
    print(x_train_cv.groupby("years_since_promotion_binary").sample(n=3, random_state=42))
    print(f"x_val_cv, fold {fold}")
    print(x_train_cv.groupby("years_since_promotion_binary").sample(n=3, random_state=42))


    model = clone(base_model)
    scaler = clone(base_scaler)

    x_train_cv = scaler.fit_transform(x_train_cv)
    x_val_cv = scaler.transform(x_val_cv)
    x_test = scaler.transform(x_test)

    model.fit(x_train_cv, y_train_cv)
    joblib.dump(model, os.path.join(model_path_cv, f"cv_model.joblib"))

    # submit
    prediction = model.predict_proba(x_val_cv)[:, 1]
    prediction = np.clip(prediction, 0, 1)

    oof_preds[val_idx] = prediction
    oof_target[val_idx] = y_val_cv

    test_preds += model.predict_proba(x_test)[:, 1]

overall_auc = roc_auc_score(oof_target, oof_preds)
print(f"Overall OOF ROC-AUC: {overall_auc:.4f}")

test_preds /= folds.n_splits
test_preds = np.clip(test_preds, 0, 1)

# make submission csv
prediction_df = pd.DataFrame({"id": test["id"], "attrition": test_preds})
prediction_df.to_csv(os.path.join(model_path,"submission.csv"), index=False)