import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor, early_stopping

from preprocessing import Preprocessor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/train.csv')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()

    os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(args.threads))

    df = pd.read_csv(args.data, low_memory=False)
    assert df.TargetValue.notna().all() and (df.TargetValue >= 0).all()

    train, holdout = train_test_split(
        df,
        test_size=.2,
        random_state=42,
    )
    validation, test = train_test_split(
        holdout,
        test_size=.5,
        random_state=42,
    )

    preprocessor = Preprocessor()
    train_features = preprocessor.fit_transform(
        train,
        np.log1p(train.TargetValue),
    )
    validation_features = preprocessor.transform(validation)
    test_features = preprocessor.transform(test)
    train_target = np.log1p(train.TargetValue)
    validation_target = np.log1p(validation.TargetValue)

    estimators = 100 if args.quick else 3000

    if sys.version_info >= (3, 15):
        third_name = 'HistGradientBoosting'
        third_model = HistGradientBoostingRegressor(
            max_iter=100 if args.quick else 6000,
            max_leaf_nodes=95,
            learning_rate=.05,
            early_stopping=True,
            n_iter_no_change=150,
            random_state=42,
        )
    else:
        from catboost import CatBoostRegressor

        third_name = 'CatBoost'
        third_model = CatBoostRegressor(
            iterations=100 if args.quick else 6000,
            depth=8,
            learning_rate=.05,
            early_stopping_rounds=150,
            thread_count=args.threads,
            verbose=False,
            random_seed=42,
        )

    models = {
        'XGBoost': XGBRegressor(
            n_estimators=estimators,
            max_depth=8,
            learning_rate=.05,
            subsample=.8,
            colsample_bytree=.8,
            tree_method='hist',
            early_stopping_rounds=80,
            n_jobs=args.threads,
            random_state=42,
        ),
        'LightGBM': LGBMRegressor(
            n_estimators=estimators,
            num_leaves=95,
            learning_rate=.05,
            verbosity=-1,
            n_jobs=args.threads,
            random_state=42,
        ),
        third_name: third_model,
    }

    for name, model in models.items():
        print('Training', name, flush=True)

        if name == 'HistGradientBoosting':
            model.fit(train_features, train_target)
            continue

        fit_args = {
            'eval_set': [(validation_features, validation_target)],
        }

        if name == 'LightGBM':
            fit_args['callbacks'] = [early_stopping(80, verbose=False)]
        if name == 'XGBoost':
            fit_args['verbose'] = False

        model.fit(train_features, train_target, **fit_args)

    validation_predictions = np.column_stack(
        [model.predict(validation_features) for model in models.values()]
    )
    test_predictions = np.column_stack(
        [model.predict(test_features) for model in models.values()]
    )
    candidates = np.array([
        (
            i / 20,
            j / 20,
            (20 - i - j) / 20,
        )
        for i in range(21)
        for j in range(21 - i)
    ])
    weights = min(
        candidates,
        key=lambda candidate: np.mean(
            (validation_predictions @ candidate - validation_target) ** 2
        ),
    )

    def metrics(log_predictions):
        predictions = np.maximum(0, np.expm1(log_predictions))
        actual = test.TargetValue
        return {
            'RMSLE': float(np.sqrt(mean_squared_error(
                np.log1p(actual),
                np.log1p(predictions),
            ))),
            'RMSE': float(np.sqrt(mean_squared_error(
                actual,
                predictions,
            ))),
            'MAE': float(mean_absolute_error(actual, predictions)),
            'R2': float(r2_score(actual, predictions)),
        }

    scores = {
        name: metrics(test_predictions[:, index])
        for index, name in enumerate(models)
    }
    scores['Ensemble'] = metrics(test_predictions @ weights)

    output = Path('artifacts')
    output.mkdir(exist_ok=True)
    joblib.dump(
        {
            'pre': preprocessor,
            'models': models,
            'weights': weights,
        },
        output / 'bundle.joblib',
        compress=3,
    )

    metadata = {
        'metrics': scores,
        'weights': dict(zip(models, weights.tolist())),
        'rows': len(df),
        'features': len(preprocessor.columns),
        'quick': args.quick,
        'split': '80/10/10; metrics on held-out test',
        'target_quantiles': df.TargetValue.quantile(
            [0, .25, .5, .75, 1]
        ).tolist(),
        'missing': (
            df.isna()
            .mean()
            .sort_values(ascending=False)
            .head(15)
            .to_dict()
        ),
    }
    (output / 'metrics.json').write_text(
        json.dumps(metadata, indent=2)
    )
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
