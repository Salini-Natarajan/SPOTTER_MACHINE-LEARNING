import numpy as np
import pandas as pd
from .preprocessing import clean_weight

def features(d, full):
    x=d[['pickup','delivery','equipment','distance','weight']].copy()
    x['weight']=clean_weight(x.weight)
    t=pd.to_datetime(d.date)
    x['dow']=t.dt.dayofweek.astype(str)
    x['weekend']=(t.dt.dayofweek>=5).astype(int)
    x['sin_year']=np.sin(2*np.pi*t.dt.dayofyear/365.25)
    x['cos_year']=np.cos(2*np.pi*t.dt.dayofyear/365.25)
    x['log_distance']=np.log(x.distance)
    x['inv_distance']=1/x.distance
    x['route']=x.pickup+'|'+x.delivery
    if full:
        for c in ['pickup_lat','pickup_lon','delivery_lat','delivery_lon','market_index','quote_signal']: x[c]=d[c]
    return x

