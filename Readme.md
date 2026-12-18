# MODEL-CICD-MLFLOW

CI/CD pipeline for an Iris classifier, built with GitHub Actions, MLflow and Databricks.

**Pipeline**
1. **Push to `main`:** Trivy security scan and tests run first.
2. **If they pass:** the model is trained and registered in Databricks as `candidate`.
3. **Push a tag (`v1.0.0`):** the model is checked and promoted to `production`.


**Demo app:** `streamlit run app.py` loads the `production` model and predicts the flower species.

## Read REPORT.md for more details