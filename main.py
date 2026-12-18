import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# import 
train = pd.read_csv("C:\Users\miron\.cache\kagglehub\competitions\playground-series-s6e12\train.csv")
test = pd.read_csv("C:\Users\miron\.cache\kagglehub\competitions\playground-series-s6e12\test.csv")

model = LinearRegression()
# model.fit()