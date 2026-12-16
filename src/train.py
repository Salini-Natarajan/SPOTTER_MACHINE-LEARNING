import json
from .data_loader import ROOT, load_data
from .data_split import split_data
from .models import fit_predict
from .evaluate import metrics
from .model_selection import best_model
from .predict import predict_final

def main():
    d,v,chart,template=load_data()
    results=[]; winners={}
    for full in [True,False]:
        mode='full' if full else 'chart'
        names=['Distance median','Ridge','Huber','CatBoost','LightGBM','XGBoost'] if full else ['Distance median','Ridge','Huber','LightGBM']
        a,b=split_data(d,'September')
        for name in names:
            p=fit_predict(name,a,b,full); r=dict(mode=mode,model=name,split='September',**metrics(b.posted_rate,p));results.append(r);print(r,flush=True)
        winner=best_model(results,mode)['model'];winners[mode]=winner
        a,b=split_data(d,'October');p=fit_predict(winner,a,b,full);r=dict(mode=mode,model=winner,split='October',**metrics(b.posted_rate,p));results.append(r);print(r,flush=True)
    selected=best_model(results)
    # The observed winner uses the common feature schema; one model serves both outputs.
    assert selected['mode']=='chart'
    predict_final(d,v,chart,template,selected['model'])
    (ROOT/'results'/'metrics.json').write_text(json.dumps(dict(results=results,winners=winners,selected=selected),indent=2))

