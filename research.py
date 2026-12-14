import numpy as np, pandas as pd, json, argparse
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, brier_score_loss, roc_curve
import joblib
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve
import hashlib, platform, sklearn
class CalibratedModel:
 def __init__(self, estimator, calibrator): self.estimator=estimator; self.calibrator=calibrator
 def predict_proba(self,X): return self.calibrator.predict_proba(logit(self.estimator.predict_proba(X)[:,1]))
def logit(p):
 p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p)).reshape(-1,1)

BASE=Path(__file__).resolve().parent
FEATURES=['time_in_hospital','num_lab_procedures','num_procedures','num_medications','number_outpatient','number_emergency','number_inpatient']
LABELS=['Hospital stay (days)','Lab procedures','Procedures','Medications','Prior outpatient visits','Prior emergency visits','Prior inpatient visits']
URL='https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip'
def synthetic():
 r=np.random.default_rng(42); n=6000
 a=np.column_stack([r.integers(1,15,n),r.integers(1,100,n),r.integers(0,7,n),r.integers(1,50,n),r.poisson(1,n),r.poisson(.5,n),r.poisson(1,n)])
 p=1/(1+np.exp(-(-3+.06*a[:,0]+.02*a[:,3]+.4*a[:,5]+.5*a[:,6])))
 d=pd.DataFrame(a,columns=FEATURES); d['patient_nbr']=np.arange(n)//2; d['encounter_id']=np.arange(n); d['age']=r.choice(['[40-50)','[50-60)','[60-70)','[70-80)'],n); d['gender']=r.choice(['Male','Female'],n); d['discharge_disposition_id']=r.choice([1,3,11,13],n,p=[.8,.17,.02,.01]); d['readmitted']=np.where(r.binomial(1,p),'<30','NO'); return d

def train(data, source, output=BASE):
 output=Path(output); output.mkdir(parents=True,exist_ok=True)
 d=data.copy(); flow={'input':len(d)}
 d=d.dropna(subset=['patient_nbr','encounter_id']).drop_duplicates('encounter_id'); flow['unique_valid_ids']=len(d)
 d=d[d.readmitted.isin(['<30','>30','NO'])]; flow['valid_outcome']=len(d)
 disp=pd.to_numeric(d.discharge_disposition_id,errors='coerce'); d=d[disp.notna() & ~disp.isin([11,13,14,19,20,21])].reset_index(drop=True); flow['eligible_discharge']=len(d)
 X=d[FEATURES].apply(pd.to_numeric,errors='coerce'); y=(d.readmitted=='<30').astype(int); g=d.patient_nbr
 def cut(ix,f,seed):
  a,b=next(GroupShuffleSplit(n_splits=1,test_size=f,random_state=seed).split(X.iloc[ix],y.iloc[ix],g.iloc[ix])); return ix[a],ix[b]
 rest,b=cut(np.arange(len(X)),.2,42); rest,h=cut(rest,.125,43); rest,c=cut(rest,1/7,44); t,v=cut(rest,1/6,45)
 partitions=dict(train=t,selection=v,calibration=c,threshold=h,test=b)
 groups=[set(g.iloc[ix]) for ix in partitions.values()]; assert sum(map(len,groups))==len(set.union(*groups))
 if any(y.iloc[ix].nunique()!=2 for ix in partitions.values()): raise ValueError('Both outcomes required in every split')
 if X.iloc[t].isna().all().any(): raise ValueError('Empty training feature')
 models={'Baseline':DummyClassifier(strategy='prior'),'Logistic regression':LogisticRegression(max_iter=500),'Random forest':RandomForestClassifier(n_estimators=60,max_depth=10,n_jobs=1,random_state=42),'Gradient boosting':HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,random_state=42)}
 results=[]; fitted={}
 for name,est in models.items():
  m=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),est); m.fit(X.iloc[t],y.iloc[t]); val=m.predict_proba(X.iloc[v])[:,1]; p=m.predict_proba(X.iloc[b])[:,1]; pred=p>=.5; fpr,tpr,_=roc_curve(y.iloc[b],p); idx=np.linspace(0,len(fpr)-1,min(100,len(fpr))).astype(int)
  results.append(dict(name=name,validation_ap=float(average_precision_score(y.iloc[v],val)),accuracy=float(accuracy_score(y.iloc[b],pred)),precision=float(precision_score(y.iloc[b],pred,zero_division=0)),recall=float(recall_score(y.iloc[b],pred,zero_division=0)),f1=float(f1_score(y.iloc[b],pred,zero_division=0)),auc=float(roc_auc_score(y.iloc[b],p)),ap=float(average_precision_score(y.iloc[b],p)),brier=float(brier_score_loss(y.iloc[b],p)),matrix=confusion_matrix(y.iloc[b],pred,labels=[0,1]).tolist(),roc=[[float(fpr[i]),float(tpr[i])] for i in idx])); fitted[name]=m
 best=max((r for r in results if r['name']!='Baseline'),key=lambda r:r['validation_ap'])['name']; est=fitted[best]
 cal=LogisticRegression().fit(logit(est.predict_proba(X.iloc[c])[:,1]),y.iloc[c]); model=CalibratedModel(est,cal)
 hp=model.predict_proba(X.iloc[h])[:,1]; threshold=float(max(np.linspace(.01,.99,99),key=lambda q:f1_score(y.iloc[h],hp>=q,zero_division=0)))
 yt=y.iloc[b].to_numpy(); p=model.predict_proba(X.iloc[b])[:,1]; raw=est.predict_proba(X.iloc[b])[:,1]
 def metrics(y,p):
  pred=p>=threshold; return dict(auc=float(roc_auc_score(y,p)),ap=float(average_precision_score(y,p)),brier=float(brier_score_loss(y,p)),f1=float(f1_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())
 selected=metrics(yt,p); _,inv=np.unique(g.iloc[b],return_inverse=True); blocks=[np.flatnonzero(inv==i) for i in range(inv.max()+1)]; rng=np.random.default_rng(77); samples=[]
 for _ in range(200):
  ix=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]); yy,pp=yt[ix],p[ix]
  if len(np.unique(yy))==2: samples.append([roc_auc_score(yy,pp),average_precision_score(yy,pp),brier_score_loss(yy,pp),f1_score(yy,pp>=threshold,zero_division=0)])
 ci={k:np.percentile(np.array(samples)[:,i],[2.5,97.5]).tolist() for i,k in enumerate(['auc','ap','brier','f1'])}
 sub=[]
 for col in ['age','gender']:
  vals=d.iloc[b][col].fillna('Unknown').astype(str).to_numpy()
  for group in sorted(set(vals)):
   ix=vals==group; yy=yt[ix]; n=int(ix.sum()); pos=int(yy.sum()); row=dict(attribute=col,group=group,n=n,positives=pos)
   if n>=50 and min(pos,n-pos)>=10: row.update(metrics(yy,p[ix]))
   sub.append(row)
 imp=permutation_importance(est,X.iloc[v],y.iloc[v],scoring='average_precision',n_repeats=5,random_state=42,n_jobs=1)
 def curve(prob):
  a,z=calibration_curve(yt,prob,n_bins=10,strategy='quantile'); return [[float(x),float(y)] for x,y in zip(z,a)]
 prec,rec,_=precision_recall_curve(yt,p)
 report=dict(training_summary={f:{'median':float(X.iloc[t][f].median()),'q25':float(X.iloc[t][f].quantile(.25)),'q75':float(X.iloc[t][f].quantile(.75)),'missing':int(X.iloc[t][f].isna().sum())} for f in FEATURES},version='3.0',source=source,rows=len(d),patients=int(g.nunique()),train=len(t),validation=len(v),test=len(b),prevalence=float(yt.mean()),selected=best,models=results,medians=X.iloc[t].median().tolist(),missing=X.isna().sum().to_dict(),cohort=flow,partitions={k:dict(rows=len(ix),patients=int(g.iloc[ix].nunique()),positive_rate=float(y.iloc[ix].mean())) for k,ix in partitions.items()},threshold=threshold,selected_metrics=selected,confidence_intervals=ci,bootstrap_valid=len(samples),subgroups=sub,importance=[dict(feature=f,mean=float(m),sd=float(z)) for f,m,z in zip(LABELS,imp.importances_mean,imp.importances_std)],calibration=dict(raw=curve(raw),calibrated=curve(p),raw_brier=float(brier_score_loss(yt,raw)),calibrated_brier=selected['brier']),pr=[[float(rec[i]),float(prec[i])] for i in np.linspace(0,len(rec)-1,min(100,len(rec))).astype(int)],environment=dict(python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__),dataset_fingerprint=hashlib.sha256(pd.util.hash_pandas_object(d,index=False).values.tobytes()).hexdigest())
 joblib.dump(dict(estimator=est,calibrator=cal),output/'model.joblib'); (output/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)); return report
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--output',type=Path,default=BASE); p.add_argument('--csv'); p.add_argument('--synthetic',action='store_true'); args=p.parse_args();
 if args.synthetic: d=synthetic(); source='Synthetic demonstration (not clinical evidence)'
 elif args.csv: d=pd.read_csv(args.csv); source='User-supplied historical research CSV (verify provenance)'
 else: p.error('Choose --csv diabetic_data.csv or --synthetic')
 print(json.dumps(train(d,source,args.output),indent=2))
