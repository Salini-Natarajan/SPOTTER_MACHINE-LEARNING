import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def metrics(y,p):
    return dict(MAE=float(mean_absolute_error(y,p)),RMSE=float(mean_squared_error(y,p)**.5),MAPE=float(np.mean(abs(y-p)/y)*100),R2=float(r2_score(y,p)))

