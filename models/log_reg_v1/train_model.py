from models.log_reg_v1.prepare_data import *
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

model_path = "models/log_reg_v1"

train = get_train()
x_train, y_train= preprocessing(train, fit_preprocess=True, return_target=True, model_path=model_path)

test = get_test()
x_test = preprocessing(test, fit_preprocess=False, return_target=False, model_path=model_path)

model = LogisticRegression()
scaler = StandardScaler().set_output(transform="pandas")
x_train = scaler.fit_transform(x_train)

# train model
model.fit(x_train, y_train)
joblib.dump(model, os.path.join(model_path, f"model.joblib"))

# submit
prediction = model.predict_proba(x_test)[:, 1]
prediction = np.clip(prediction, 0, 1)

# make submission csv
prediction_df = pd.DataFrame({"id":test["id"], "attrition":prediction})
prediction_df.to_csv(os.path.join(model_path,"submission.csv"), index=False)