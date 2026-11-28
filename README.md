# Telco Churn MLOps — Synthetic Dataset

XGBoost churn prediction with CI/CD.

Screenshots:

https://github.com/Leonid328/telco-churn-mlops-synthetic-06/tree/develop/docs/screenshots

```
src/features/build_features.py
src/models/train.py
src/api/main.py
tests/conftest.py
tests/unit/test_features.py
tests/unit/test_model.py
tests/unit/test_schema.py
tests/unit/test_drift.py
tests/integration/test_api.py
tests/smoke/test_smoke.py
.github/workflows/ml-pipeline.yml
.github/workflows/drift-check.yml
Dockerfile
```

Quality gates: ROC-AUC >= 0.82, F1 >= 0.70, Precision >= 0.75, features = 19.

```bash
git clone https://github.com/Leonid328/telco-churn-mlops-synthetic-06
cd telco-churn-mlops-synthetic-06
pip install -r requirements-dev.txt
pytest tests/unit/test_features.py tests/unit/test_schema.py -v
pytest tests/unit/test_model.py -v -m slow
pytest tests/unit/ --cov=src --cov-report=html --cov-fail-under=80
flake8 src/ tests/ --max-line-length 100
black --check src/ tests/
mypy src/ --ignore-missing-imports
```

Lab 2:

tests/unit/test_model.py — MIN_AUC = 0.99 then restore 0.82

src/features/build_features.py — import nonexistent_lib then remove it

tests/conftest.py — tenure as str then restore int

Secrets: GHCR_TOKEN, STAGING_HOST, STAGING_SSH_KEY, PROD_HOST, PROD_SSH_KEY, MLFLOW_TRACKING_URI, DISCORD_WEBHOOK
