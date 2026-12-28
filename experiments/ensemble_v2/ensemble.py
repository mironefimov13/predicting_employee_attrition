from prepare_data import *
import os
import joblib
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

log_reg_v2_csv = pd.read_csv("../log_reg_v2/output/cv/submission.csv")
rf_v1_csv = pd.read_csv("../rf_v1/output/cv/submission.csv")
tabpfn_v1_csv = pd.read_csv("../tabpfn_v1/output/submission.csv")

ensemble_v2 = log_reg_v2_csv.copy()
ensemble_v2["attrition"] = 0.6*log_reg_v2_csv["attrition"]+0.4*rf_v1_csv["attrition"]
ensemble_v2["attrition"] = 0.6*tabpfn_v1_csv["attrition"]+0.4*ensemble_v2["attrition"]

ensemble_v2.to_csv(os.path.join("output","submission.csv"), index=False)