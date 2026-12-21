import argparse,json,os
from pathlib import Path
import sys
import joblib,numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor,early_stopping
from preprocessing import Preprocessor

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',default='data/train.csv');p.add_argument('--quick',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args()
 os.environ.setdefault('LOKY_MAX_CPU_COUNT',str(a.threads))
 df=pd.read_csv(a.data,low_memory=False); assert df.TargetValue.notna().all() and (df.TargetValue>=0).all()
 tr,hold=train_test_split(df,test_size=.2,random_state=42); va,te=train_test_split(hold,test_size=.5,random_state=42)
 pre=Preprocessor(); X=pre.fit_transform(tr,np.log1p(tr.TargetValue)); V=pre.transform(va); T=pre.transform(te); y=np.log1p(tr.TargetValue); v=np.log1p(va.TargetValue)
 n=100 if a.quick else 3000
 if sys.version_info >= (3,15):
  third_name='HistGradientBoosting'
  third_model=HistGradientBoostingRegressor(max_iter=100 if a.quick else 6000,max_leaf_nodes=95,learning_rate=.05,early_stopping=True,n_iter_no_change=150,random_state=42)
 else:
  from catboost import CatBoostRegressor
  third_name='CatBoost'
  third_model=CatBoostRegressor(iterations=100 if a.quick else 6000,depth=8,learning_rate=.05,early_stopping_rounds=150,thread_count=a.threads,verbose=False,random_seed=42)
 models={'XGBoost':XGBRegressor(n_estimators=n,max_depth=8,learning_rate=.05,subsample=.8,colsample_bytree=.8,tree_method='hist',early_stopping_rounds=80,n_jobs=a.threads,random_state=42),'LightGBM':LGBMRegressor(n_estimators=n,num_leaves=95,learning_rate=.05,verbosity=-1,n_jobs=a.threads,random_state=42),third_name:third_model}
 for name,m in models.items():
  print('Training',name,flush=True)
  if name=='HistGradientBoosting':
   m.fit(X,y); continue
  kw={'eval_set':[(V,v)]};
  if name=='LightGBM':kw['callbacks']=[early_stopping(80,verbose=False)]
  if name=='XGBoost':kw['verbose']=False
  m.fit(X,y,**kw)
 pv=np.column_stack([m.predict(V) for m in models.values()]); pt=np.column_stack([m.predict(T) for m in models.values()]); candidates=np.array([(i/20,j/20,(20-i-j)/20) for i in range(21) for j in range(21-i)]); w=min(candidates,key=lambda w:np.mean((pv@w-v)**2))
 def metrics(log):
  pred=np.maximum(0,np.expm1(log)); actual=te.TargetValue; return {'RMSLE':float(np.sqrt(mean_squared_error(np.log1p(actual),np.log1p(pred)))),'RMSE':float(np.sqrt(mean_squared_error(actual,pred))),'MAE':float(mean_absolute_error(actual,pred)),'R2':float(r2_score(actual,pred))}
 scores={name:metrics(pt[:,i]) for i,name in enumerate(models)}; scores['Ensemble']=metrics(pt@w)
 out=Path('artifacts');out.mkdir(exist_ok=True);joblib.dump({'pre':pre,'models':models,'weights':w},out/'bundle.joblib',compress=3)
 meta={'metrics':scores,'weights':dict(zip(models,w.tolist())),'rows':len(df),'features':len(pre.columns),'quick':a.quick,'split':'80/10/10; metrics on held-out test','target_quantiles':df.TargetValue.quantile([0,.25,.5,.75,1]).tolist(),'missing':df.isna().mean().sort_values(ascending=False).head(15).to_dict()};(out/'metrics.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
