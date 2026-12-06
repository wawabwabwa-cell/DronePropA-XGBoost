"""Load an already-trained XGBoost JSON model and predict from the team's 112-feature CSV.

Example (normal examples from unseen drones):
  python predict_saved_xgb.py --features features.csv --task task2 --drone 2

This is inference, not training or leave-one-route-out CV.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

LABELS = {
    'task1': ['Normal', 'Damaged'],
    'task2': ['Normal', 'F1_edge_cut', 'F2_crack', 'F3_surface_cut'],
    'task3': ['Normal'] + [f'F{i}_SV{j}' for i in (1, 2, 3) for j in (1, 2, 3)]
}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--features',default='features.csv')
    p.add_argument('--task',choices=list(LABELS),default='task2')
    p.add_argument('--drone',type=int,choices=[1,2,3],default=2)
    p.add_argument('--out',default='predictions.csv')
    a=p.parse_args()
    model_path=Path(__file__).resolve().parent/'models'/f'xgb_{a.task}_D1all.json'
    clf=XGBClassifier()
    clf.load_model(str(model_path))
    df=pd.read_csv(a.features,encoding='utf-8-sig')
    required=['flight','F','SV','SP','t','D','R','win','label']
    if list(df.columns[:8]) != required[:8] or df.columns[-1]!='label':
        raise ValueError('features.csv column order differs from original team data')
    df=df[df.D==a.drone].copy()
    X=df.iloc[:,8:-1].to_numpy(dtype=np.float32)
    if X.shape[1] != 112:
        raise ValueError('Expected 112 features in original order')
    label_id=clf.predict(X).astype(int)
    out=df[required[:8]].copy()
    out['predicted_id']=label_id
    out['predicted_label']=[LABELS[a.task][i] for i in label_id]
    out.to_csv(a.out,index=False,encoding='utf-8-sig')
    print('Model:',model_path.name)
    print('Predictions:',len(out),'rows ->',a.out)
    print('Predicted Normal: {:.2%}'.format((label_id==0).mean()))

if __name__=='__main__':main()
