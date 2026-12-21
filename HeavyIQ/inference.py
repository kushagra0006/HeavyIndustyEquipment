from functools import lru_cache
from pathlib import Path
import joblib,numpy as np,pandas as pd
@lru_cache(maxsize=1)
def load():return joblib.load(Path(__file__).parent/'artifacts/bundle.joblib')
def predict(df):
 b=load(); required={'TransactionDate','ManufactureYear','OperationalHoursMeter'}; missing=required-set(df.columns)
 if missing:raise ValueError('Missing required columns: '+', '.join(sorted(missing)))
 if df.empty:raise ValueError('No records')
 x=b['pre'].transform(df); logs=np.column_stack([m.predict(x) for m in b['models'].values()]); return np.maximum(0,np.expm1(logs@b['weights']))
