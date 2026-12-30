from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


@lru_cache(maxsize=1)
def load():
    return joblib.load(Path(__file__).parent / 'artifacts/bundle.joblib')


def predict(df):
    bundle = load()
    required = {
        'TransactionDate',
        'ManufactureYear',
        'OperationalHoursMeter',
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            'Missing required columns: ' + ', '.join(sorted(missing))
        )
    if df.empty:
        raise ValueError('No records')

    features = bundle['pre'].transform(df)
    logs = np.column_stack(
        [model.predict(features) for model in bundle['models'].values()]
    )
    return np.maximum(
        0,
        np.expm1(logs @ bundle['weights']),
    )
