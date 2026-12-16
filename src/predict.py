import pandas as pd
import numpy as np
import joblib
from .data_loader import ROOT, load_data
from .models import fit_predict
from .feature_engineering import features

def predict_final(d,v,chart,template,name):
    combined=pd.concat([v,chart],ignore_index=True)
    p=fit_predict(name,d,combined,False,ROOT/"models"/"final.joblib")
    template['predicted_rate']=template.load_id.map(pd.Series(p[:len(v)],index=v.load_id)).round(2)
    template.to_csv(ROOT/'validation_predictions.csv',index=False)
    chart['predicted_rate']=p[len(v):].round(2);chart.to_csv(ROOT/'december_predictions.csv',index=False)


def predict_saved(frame, path=ROOT/'models'/'final.joblib'):
    bundle=joblib.load(path)
    x=features(frame,bundle['full'])[bundle['columns']]
    for c, levels in bundle['categories'].items():
        x[c]=pd.Categorical(x[c],categories=levels)
    return np.maximum(1,bundle['model'].predict(x)*frame.distance.to_numpy())
