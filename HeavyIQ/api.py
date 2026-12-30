from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, Field

from inference import load, predict


app = FastAPI(title='HeavyIQ')


class Records(BaseModel):
    records: list[dict[str, Any]] = Field(min_length=1, max_length=10000)





@app.get('/health')
def health():
    try:
        load()
        return {'ready': True}
    except FileNotFoundError:
        raise HTTPException(503, 'Train models first')


@app.post('/predict')


def run(body: Records):
    try:
        predictions = predict(pd.DataFrame(body.records))
        return {'predictions': predictions.tolist()}
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except FileNotFoundError:
        raise HTTPException(503, 'Train models first')
