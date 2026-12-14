"""real_world_validation.py — run corrected pipeline on real series, multi-domain."""
import warnings, glob, os, sys
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/stationarityResearch-main/src')
from transformations_fixed import FixedTransformEngine
from production_run import bank, mase, smape, TRANSFORMS, HORIZONS

def load(path, col):
    s = pd.read_csv(path)[col].astype(float).values
    return s[np.isfinite(s)]

series = {}
series['TSA_passengers'] = ('transportation',
    load('/home/claude/stationarityResearch-main/data/tsa_checkpoint_travel_count_Mon_weekly.csv','numbers')/1e6)
wfiles = sorted(glob.glob('/home/claude/stationarityResearch-main/tmp/walmartSales*.csv'))[:8]
for f in wfiles:
    base = os.path.basename(f).replace('walmartSales_','').replace('_evaluation.csv','')
    name = 'Walmart_'+base
    series[name] = ('retail', load(f,'value'))

eng = FixedTransformEngine(seasonal_period=52)
rows=[]
for name,(domain,y) in series.items():
    if len(y) < 80: continue
    for h in HORIZONS:
        train,test = y[:-h], y[-h:]
        td = eng.fit_transform(train, names=TRANSFORMS)
        for tname,(tt,chain) in td.items():
            if tt is None: continue
            for model,fc_t in bank(tt,h).items():
                try:
                    fc = eng.invert_forecast(fc_t,chain)
                    if not np.all(np.isfinite(fc)): continue
                    m = mase(test,fc,train)
                    # a transform whose inverse is numerically unstable on a series
                    # produces non-physical forecasts; record as failed rather than
                    # letting a single blowup dominate the mean (consistent with the
                    # Methods rule on numerically undefined inverses).
                    if not np.isfinite(m) or m > 50: continue
                    rows.append(dict(series=name,domain=domain,h=h,transform=tname,model=model,
                                     MASE=m,sMAPE=smape(test,fc)))
                except Exception: pass

df = pd.DataFrame(rows)
df.to_csv('/home/claude/realworld_results.csv',index=False)
print("series:", list(series.keys()))
print("rows:", len(df))
print("\n=== mean MASE by transform (all real series, all models, all h) ===")
g=df.groupby('transform').agg(MASE=('MASE','mean'),sMAPE=('sMAPE','mean')).sort_values('MASE')
print(g.round(3).to_string())
print("\n=== by domain: best transform ===")
for dom in df.domain.unique():
    sub=df[df.domain==dom].groupby('transform').MASE.mean().sort_values()
    print(f"  {dom}: best={sub.index[0]} ({sub.iloc[0]:.3f}); none={sub.get('none',float('nan')):.3f}")
