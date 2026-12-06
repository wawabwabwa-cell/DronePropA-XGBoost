"""Exploratory ablation: XGBoost type-4 with/without FFT-based features, same five routes."""
import argparse, csv
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
from train_xgb_team import train,to_csv

p=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--features',default='features.csv')
ap.add_argument('--output',default='xgb_results')
a=ap.parse_args()
csv_path=Path(a.features)
with open(csv_path,encoding='utf-8-sig',newline='') as f:
    names=next(csv.reader(f))[8:-1]
X=np.loadtxt(csv_path,delimiter=',',skiprows=1,usecols=range(8,120),dtype=np.float32,encoding='utf-8-sig')
M=np.loadtxt(csv_path,delimiter=',',skiprows=1,usecols=range(1,8),dtype=np.int16,encoding='utf-8-sig')
F,SV,SP,T,D,R,WIN=M.T
m=D==1
fft=[i for i,c in enumerate(names) if '_b' in c or c.endswith('_peakHz')]
timed=[i for i,c in enumerate(names) if i not in fft]
no_motor=[i for i,c in enumerate(names) if not c.startswith('mot_')]
assert len(fft)==81 and len(timed)==31 and len(no_motor)==108
rows=[]
for nm,ids in [('no_fft',timed),('fft_only',fft),('no_motor',no_motor)]:
    pr=np.full(len(F),-1,dtype=np.int8)
    for t in range(1,6):
        a=m&(T!=t);b=m&(T==t)
        model=train(X[a][:,ids],F[a],ntrees=150,threads=4)
        pr[b]=model.predict(X[b][:,ids]).astype(np.int8)
    yi=F[m];pi=pr[m]
    row={'variant':nm,'feature_count':len(ids),'accuracy':float(accuracy_score(yi,pi)),
         'macro_f1':float(f1_score(yi,pi,average='macro')),
         'fast_accuracy':float(accuracy_score(yi[SP[m]==1],pi[SP[m]==1])),
         'slow_accuracy':float(accuracy_score(yi[SP[m]==2],pi[SP[m]==2]))}
    rows.append(row)
    print(row,flush=True)
out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
to_csv(out/'fft_ablation.csv',rows)
