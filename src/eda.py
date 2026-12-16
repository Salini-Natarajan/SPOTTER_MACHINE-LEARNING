import json
from .data_loader import ROOT, load_data

def audit(frame):
    return {'rows':len(frame),'columns':list(frame.columns),'missing':frame.isna().sum().to_dict(),'duplicates':int(frame.duplicated().sum()),'nonpositive_weight':int((frame.weight<=0).sum()),'date_min':str(frame.date.min()),'date_max':str(frame.date.max()),'pickup_cities':int(frame.pickup.nunique()),'numeric_summary':frame.select_dtypes('number').describe().to_dict()}

def main():
    d,v,c,t=load_data()
    result={'training':audit(d),'validation':audit(v),'december':audit(c),'unseen_pickup':sorted(set(v.pickup)-set(d.pickup))}
    (ROOT/'results'/'eda.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
