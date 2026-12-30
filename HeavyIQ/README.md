---
title: HeavyIQ
sdk: docker
app_port: 7860
---





## Methodology
Preserves date, age, usage, specification presence, median imputation, smoothed five-fold OOF target encoding, frequency and ordinal encoding, and log target from the original notebook. Fits preprocessing only on training split. Uses 80/10/10 random splits, early stopping and simplex grid ensemble weights, and held-out test metrics. On Python versions below 3.15, CatBoost uses the validation split for early stopping; the Python 3.15 histogram gradient booster uses an internal training split for early stopping. Fixed hyperparameters are practical defaults, not the original search results; scores will differ. No claim of reproducing the original 0.199 RMSLE. Random splits do not establish future-date or unseen-equipment generalization. Global feature importance is not SHAP. MLflow and drift monitoring are not implemented. Single-record predictions are unreliable with sparse specifications. Currency is unspecified. Dataset and trained artifacts are not included. 
