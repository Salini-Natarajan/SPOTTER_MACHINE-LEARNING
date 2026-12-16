from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from .feature_engineering import features
import joblib
import yaml
from .data_loader import ROOT

def lightgbm_config():
    return yaml.safe_load((ROOT/"configs"/"model_config.yaml").read_text())

def fit_predict(name, a, b, full, save_path=None):
    x,z=features(a,full),features(b,full)
    cats=['pickup','delivery','equipment','dow','route']
    y=a.posted_rate/a.distance
    if name=='Distance median': return np.full(len(b),y.median())*b.distance.to_numpy()
    if name in ['Ridge','Huber']:
        # Route one-hot is omitted for linear baseline to avoid overfitting rare routes.
        x=x.drop(columns='route');z=z.drop(columns='route');cats.remove('route')
        nums=[c for c in x if c not in cats]
        prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cats),('num',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler()),nums)])
        model=make_pipeline(prep,Ridge(alpha=10) if name=='Ridge' else HuberRegressor(max_iter=250,epsilon=1.35))
    elif name=='CatBoost':
        model=CatBoostRegressor(iterations=550,depth=6,learning_rate=.07,loss_function='MAE',cat_features=cats,verbose=False,thread_count=4,random_seed=42,allow_writing_files=False)
    else:
        for c in cats:
            levels=pd.Index(x[c].unique()); x[c]=pd.Categorical(x[c],categories=levels);z[c]=pd.Categorical(z[c],categories=levels)
        model=LGBMRegressor(**lightgbm_config()) if name=='LightGBM' else XGBRegressor(n_estimators=450,max_depth=5,learning_rate=.05,objective='reg:absoluteerror',enable_categorical=True,tree_method='hist',n_jobs=4,random_state=42)
    model.fit(x,y)
    if save_path is not None:
        joblib.dump({"model": model, "categories": {c: list(x[c].cat.categories) for c in cats if isinstance(x[c].dtype, pd.CategoricalDtype)}, "columns": list(x.columns), "full": full}, save_path)
    return np.maximum(1,model.predict(z)*b.distance.to_numpy())

