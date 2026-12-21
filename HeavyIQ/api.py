from fastapi import FastAPI,HTTPException
from pydantic import BaseModel,Field
from typing import Any
import pandas as pd
from inference import predict,load
app=FastAPI(title='HeavyIQ')
class Records(BaseModel):
 records:list[dict[str,Any]]=Field(min_length=1,max_length=10000)
@app.get('/health')
def health():
 try:load();return {'ready':True}
 except FileNotFoundError:raise HTTPException(503,'Train models first')
@app.post('/predict')
def run(body:Records):
 try:return {'predictions':predict(pd.DataFrame(body.records)).tolist()}
 except ValueError as e:raise HTTPException(422,str(e))
 except FileNotFoundError:raise HTTPException(503,'Train models first')
