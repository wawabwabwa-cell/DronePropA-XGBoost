"""Learn XGBoost using the team's 112 extracted features; same five-route holdout as 4_model_rf.py.
Usage: python train_xgb_team.py --features features.csv --output xgb_results
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TASKS={'task1':['Normal','Damaged'], 'task2':['Normal','F1: edge cut','F2: crack','F3: surface cut'],
       'task3':['Normal']+[f'F{i}-SV{j}' for i in range(1,4) for j in range(1,4)]}

def to_csv(path, rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def train(X,y,ntrees=300,threads=4):
    classes,counts=np.unique(y,return_counts=True)
    assert np.array_equal(classes,np.arange(len(classes)))
    wts=(len(y)/(len(classes)*counts))[y]
    clf=XGBClassifier(n_estimators=ntrees,max_depth=3,learning_rate=.10,
        min_child_weight=3,subsample=.85,colsample_bytree=.9,reg_lambda=3,
        objective='binary:logistic' if len(classes)==2 else 'multi:softprob',
        eval_metric='logloss' if len(classes)==2 else 'mlogloss',
        tree_method='hist',n_jobs=threads,random_state=0)
    clf.fit(X,y,sample_weight=wts,verbose=False)
    return clf

def plot_confusion(y,p,labels,out):
    n=len(labels);mat=confusion_matrix(y,p,labels=np.arange(n),normalize='true')
    fig,ax=plt.subplots(figsize=(max(5.5,n*1.05),max(4.5,n*.82)))
    ax.imshow(mat,vmin=0,vmax=1,cmap='Blues')
    ax.set_xticks(range(n),labels,rotation=45,ha='right');ax.set_yticks(range(n),labels)
    ax.set_ylabel('Actual');ax.set_xlabel('Predicted')
    for i in range(n):
        for j in range(n):
            ax.text(j,i,f'{100*mat[i,j]:.0f}%',ha='center',va='center',
                color='white' if mat[i,j]>.5 else 'black',fontsize=8)
    fig.tight_layout();fig.savefig(out,dpi=160);plt.close(fig)

def main(a):
    ts=time.time();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    with open(a.features,encoding='utf-8-sig',newline='') as f:hdr=next(csv.reader(f))
    if hdr[:8]!=['flight','F','SV','SP','t','D','R','win'] or hdr[-1]!='label':
        raise ValueError('Not the expected team features.csv')
    names=hdr[8:-1]
    X=np.loadtxt(a.features,delimiter=',',skiprows=1,usecols=range(8,len(hdr)-1),dtype=np.float32,encoding='utf-8-sig')
    meta=np.loadtxt(a.features,delimiter=',',skiprows=1,usecols=range(1,8),dtype=np.int16,encoding='utf-8-sig')
    assert X.shape[1]==112 and np.isfinite(X).all()
    F,SV,SP,T,D,R,WIN=meta.T
    mask=D==1;ext=D!=1
    print('Loaded',len(X),'windows,',len(names),'features, D1',mask.sum(),'D2+D3',ext.sum(),flush=True)
    summary,folds,external,pr_rows=[] ,[],[],[]
    for task,labels in TASKS.items():
        y= (F!=0).astype(int) if task=='task1' else F.astype(int) if task=='task2' else np.where(F==0,0,3*(F-1)+SV).astype(int)
        pred=np.full(len(X),-1,dtype=int)
        fimp=[]
        print('TASK',task,flush=True)
        for route in range(1,6):
            tr=mask&(T!=route);te=mask&(T==route)
            clf=train(X[tr],y[tr],a.trees,a.threads)
            pred[te]=clf.predict(X[te]).astype(int)
            fimp.append(clf.feature_importances_)
            row={'task':task,'holdout_route':route,'test_windows':int(te.sum()),
                 'accuracy':float(accuracy_score(y[te],pred[te])),
                 'macro_f1':float(f1_score(y[te],pred[te],average='macro'))}
            folds.append(row)
            print(' route',route,'n',row['test_windows'],'accuracy',round(row['accuracy'],4),'F1',round(row['macro_f1'],4),flush=True)
        assert (pred[mask]>=0).all()
        ys=y[mask];ps=pred[mask];speed=SP[mask]
        summ={'task':task,'windows':int(mask.sum()),'accuracy':float(accuracy_score(ys,ps)),
              'macro_f1':float(f1_score(ys,ps,average='macro')),
              'fast_accuracy':float(accuracy_score(ys[speed==1],ps[speed==1])),
              'slow_accuracy':float(accuracy_score(ys[speed==2],ps[speed==2])),
              'sd_fold_accuracy':float(np.std([r['accuracy'] for r in folds if r['task']==task]))}
        summary.append(summ)
        plot_confusion(ys,ps,labels,out/f'confusion_{task}.png')
        avg=np.mean(fimp,axis=0)
        imp=[{'feature':names[i],'importance':float(avg[i])} for i in np.argsort(-avg)]
        to_csv(out/f'importance_{task}.csv',imp)
        for row_i in np.flatnonzero(mask):
            pr_rows.append({'task':task,'csv_row':int(row_i+2),'holdout_route':int(T[row_i]),
                            'speed':int(SP[row_i]),'actual':int(y[row_i]),'predicted':int(pred[row_i])})
        print(' POOLED',json.dumps(summ),flush=True)
        clf=train(X[mask],y[mask],a.trees,a.threads)
        clf.save_model(str(out/f'xgb_{task}_D1all.json'))
        for d in (2,3):
            test=D==d
            rate=float((clf.predict(X[test])==0).mean())
            external.append({'task':task,'drone':d,'normal_windows':int(test.sum()),'normal_prediction_rate':rate})
            print(' external D',d,'normal-rate',round(rate,4),flush=True)
    to_csv(out/'summary.csv',summary);to_csv(out/'fold_results.csv',folds)
    to_csv(out/'external_normal.csv',external);to_csv(out/'oof_predictions.csv',pr_rows)
    with open(out/'protocol.json','w',encoding='utf-8') as f:
        json.dump({'source':'team features.csv','rows':len(X),'feature_count':len(names),
                   'cv':'D1 only; hold out one of 5 flight paths, pooled predictions',
                   'external':'train all D1 and predict D2+D3 normal cases',
                   'model':{'n_estimators':a.trees,'max_depth':3,'learning_rate':.10,
                            'min_child_weight':3,'subsample':.85,'colsample_bytree':.9,'reg_lambda':3,
                            'class_balanced_sample_weights':True,'random_seed':0},
                   'task_classes':TASKS},f,ensure_ascii=False,indent=2)
    print('DONE elapsed_s',round(time.time()-ts,1),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--features',default='features.csv');ap.add_argument('--output',default='xgb_results');ap.add_argument('--trees',type=int,default=300);ap.add_argument('--threads',type=int,default=4)
    main(ap.parse_args())
