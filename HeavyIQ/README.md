---
title: HeavyIQ
sdk: docker
app_port: 7860
---
# HeavyIQ
Industrial equipment selling-price prediction, adapted from the supplied Kaggle notebook.

## Windows setup (Python 3.11, 3.13, or 3.15)
Download the competition train.csv from Kaggle (heavy-equipment-selling-price-prediction-challenge) and place it in data/train.csv. Do not publish competition data unless permitted.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py --quick
streamlit run app.py
```
For Python 3.11, use `py -3.11` when creating the virtual environment. The requirements select package versions compatible with each supported Python version.
For Python 3.15, use `py -3.15` when creating the virtual environment. Python 3.15 uses newer dependency versions and substitutes scikit-learn's histogram gradient boosting for CatBoost, which does not provide a Python 3.15 Windows wheel. Python 3.14 is not currently tested.
Stop Streamlit, then run `python train.py --threads 4` for full training and restart the app. Quick mode still uses the full dataset but fewer trees. Full training can take considerable time. The API is optional: `uvicorn api:app --port 8000` then visit http://localhost:8000/docs. The dashboard and API share inference code, but run independently.

## Deployment
Train locally first. Include artifacts/bundle.joblib and artifacts/metrics.json in the deployment repository (use Git LFS for large files). Only load trusted artifacts. Create a Hugging Face Docker Space and push the repository, or create a Render Docker web service. The Dockerfile launches Streamlit and respects PORT. Check host memory and storage limits; three models may exceed free-tier resources. The API can be deployed separately with `uvicorn api:app --host 0.0.0.0 --port $PORT` as the container command. Never upload private data or credentials. Check competition rules before publishing models or encoding mappings, which contain category values and target statistics.

## Methodology
Preserves date, age, usage, specification presence, median imputation, smoothed five-fold OOF target encoding, frequency and ordinal encoding, and log target from the original notebook. Fits preprocessing only on training split. Uses 80/10/10 random splits, early stopping and simplex grid ensemble weights, and held-out test metrics. On Python versions below 3.15, CatBoost uses the validation split for early stopping; the Python 3.15 histogram gradient booster uses an internal training split for early stopping. Fixed hyperparameters are practical defaults, not the original search results; scores will differ. No claim of reproducing the original 0.199 RMSLE. Random splits do not establish future-date or unseen-equipment generalization. Global feature importance is not SHAP. MLflow and drift monitoring are not implemented. Single-record predictions are unreliable with sparse specifications. Currency is unspecified. Dataset and trained artifacts are not included. 
