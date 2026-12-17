# Automated ML Pipeline: Security Scan, Testing, Training and Promotion

**Repository:** [Felix-John-coder/MODEL-CICD-MLFLOW](https://github.com/Felix-John-coder/MODEL-CICD-MLFLOW)
**Model:** Iris flower classifier (scikit-learn Random Forest)
**Stack:** GitHub Actions, Aqua Security Trivy, pytest, MLflow, Databricks (Unity Catalog), Streamlit
**Date:** 18 December 2026

---

## 1. Summary

This project automates the full lifecycle of a machine learning model with three chained GitHub Actions workflows:

| # | Workflow | Trigger | Purpose |
|---|---|---|---|
| 1 | `Test_scan_ML` | Push or pull request to `main` | Security scan and tests |
| 2 | `Train_ML` | Workflow 1 completes successfully on `main` | Train and register the model as `candidate` |
| 3 | `promote_ML` | Push of a tag matching `v*` | Validate the candidate and promote it to `production` |

Code reaches training only after it passes the security scan and tests. A model reaches production only after it passes an accuracy gate and a prediction smoke test. A small Streamlit app then serves whichever model holds the `production` alias.

---

## 2. Architecture

```mermaid
flowchart LR
    A[Push or PR to main] --> B[Workflow 1: Test_scan_ML<br/>Trivy, pip check,<br/>compile, pytest]
    B -- success --> C[Workflow 2: Train_ML]
    B -- failure --> X[Stop: no training]
    C --> D[(MLflow on Databricks)]
    D --> E[Unity Catalog model<br/>alias: candidate]
    F[Push tag v*] --> G[Workflow 3: promote_ML]
    E --> G
    G --> H{Accuracy gate<br/>and smoke test}
    H -- pass --> I[Alias: production]
    H -- fail --> J[Job fails]
    I --> K[Streamlit app<br/>app.py]
```

| Component | Role |
|---|---|
| GitHub Actions | Runs the three workflows on GitHub-hosted Ubuntu runners (Python 3.12) |
| Trivy (Aqua Security) | Filesystem scan for vulnerabilities, secrets and misconfigurations |
| pytest | Checks that the model trains and predicts correctly |
| MLflow client | Sends parameters, metrics and the model from the runner to Databricks |
| Databricks | Hosts the MLflow tracking server and the Unity Catalog model registry |
| Streamlit (`app.py`) | Loads the `production` model and predicts from user input |

Databricks stores the results only. Training happens on the GitHub runner.

---

## 3. Repository layout

```
MODEL-CICD-MLFLOW/
├── .github/workflows/
│   ├── test_scan_ml.yml     # Workflow 1
│   ├── train_ml.yml         # Workflow 2
│   └── promote_ml.yml       # Workflow 3
├── src/
│   ├── train.py             # train, autolog, register, set "candidate"
│   └── promote.py           # validate, set "production"
├── tests/
│   └── test_model.py        # pytest tests
├── app.py                   # Streamlit app for the production model
├── requirements.txt
└── docs/architecture.md
```

---

## 4. Workflow 1: `Test_scan_ML`

**Triggers:** push to `main`, pull request to `main`, manual run.
**Job:** *Validate ML Project*, on `ubuntu-latest` with Python 3.12 and pip caching.

| Step | What it does |
|---|---|
| Install dependencies | `pip install -r requirements.txt` |
| **Trivy filesystem scan** | `aquasecurity/trivy-action@v0.35.0` with `scan-type: fs` and scanners `vuln,secret,misconfig`. It fails the job (`exit-code: 1`) on any **HIGH** or **CRITICAL** finding |
| Dependency consistency | `pip check` finds broken or conflicting package requirements |
| Compile check | `python -m compileall -q src tests` catches syntax errors |
| Automated tests | `pytest -v tests/` |

**Tests in `tests/test_model.py`**

1. `test_iris_model_training`: trains the pipeline on an 80/20 stratified split, then asserts accuracy of at least **0.85** and that there is one prediction per test row.
2. `test_model_prediction_output`: trains on the full dataset and asserts a sample prediction is one of the three valid classes (0, 1 or 2).

A `concurrency` group cancels an older run on the same branch when a newer one starts.

---

## 5. Workflow 2: `Train_ML`

**Triggers:** `workflow_run`, which fires when `Test_scan_ML` completes on `main`, plus manual run.
**Condition:** the training job runs only if the triggering workflow's conclusion was `success`, so failed scans or tests never reach training.

**Steps:** check out the code, set up Python 3.12, install `mlflow` and `scikit-learn`, then run `python src/train.py`.

**What `src/train.py` does**

1. Connects to Databricks (`MLFLOW_TRACKING_URI=databricks`).
2. Logs to the workspace experiment `/Users/aghedofelix13@gmail.com/iris-classification`.
3. Enables `mlflow.sklearn.autolog`, which records parameters, training metrics, an input example and the model, and registers it as `workspace.default.iris_flower_classifier`.
4. Trains a pipeline of `StandardScaler` and `RandomForestClassifier` (100 trees, `random_state=42`) on an 80/20 stratified split.
5. Logs the held-out score as `test_accuracy`.
6. Finds the model version created by this run and sets the alias **`candidate`** on it.

```python
mlflow.sklearn.autolog(
    log_models=True,
    log_input_examples=True,
    registered_model_name=MODEL_NAME,
)
```

---

## 6. Workflow 3: `promote_ML`

**Triggers:** pushing a tag that starts with `v`, plus manual run. The job itself runs only for a tag push.

```bash
git tag v1.0.0
git push origin v1.0.0
```

**What `src/promote.py` does**

1. Finds the model version that holds the `candidate` alias.
2. **Accuracy gate:** reads `test_accuracy` from the candidate's run and stops if it is below **0.90**.
3. **Smoke test:** loads the model with `mlflow.pyfunc.load_model` and predicts one sample row.
4. Sets the alias **`production`** on that version and adds a tag to it.

If any step fails, the script exits with code 1 and the job fails.

---

## 7. Serving app (`app.py`)

A Streamlit app that loads `models:/<model>@production` from MLflow and lets a user enter the four flower measurements to get a predicted species (setosa, versicolor or virginica). Because it follows the alias, it picks up each newly promoted version without code changes. Its tracking server, model name and alias come from the environment variables `MLFLOW_TRACKING_URI`, `MLFLOW_REGISTERED_MODEL` and `MLFLOW_MODEL_ALIAS`.

---

## 8. Authentication and secrets

Workflows 2 and 3 read two GitHub repository secrets and pass them to the job as environment variables.

| Secret | Purpose |
|---|---|
| `DATABRICKS_HOST` | Workspace address, up to `.com` only |
| `DATABRICKS_TOKEN` | Personal access token with the `all-apis` scope |

Neither value is stored in the repository. Trivy's `secret` scanner also helps catch tokens that are committed by mistake.

---

## 9. Results

| Item | Value |
|---|---|
| Experiment | `iris-classification` |
| Registered model | `workspace.default.iris_flower_classifier` |
| `candidate` alias | Set by every successful training run |
| `production` alias | Set by every successful tag promotion |
| Test accuracy | _add your value from the Databricks run_ |
| Latest promoted version | _add version number_ |

_Add screenshots here: the three successful workflow runs, the experiment run page, the model versions page in Catalog showing the aliases, and the Streamlit app._

---

## 10. Problems encountered and fixes

| Problem | Cause | Fix |
|---|---|---|
| `INVALID_PARAMETER_VALUE: invalid experiment name` | Databricks needs a full workspace path | Use `/Users/<email>/iris-classification` |
| Model registration rejected | Unity Catalog needs a three-part name | Use `catalog.schema.model` |
| `403: token does not have required scopes: all-apis` | Token created with limited scopes | Generate a new token with the `all-apis` scope and update the GitHub secret |
| `Cannot set alias... status 'PENDING_REGISTRATION'` | The failed upload left the version unfinished | Fixed the token scope |
| Duplicate models logged | Autolog and a manual `log_model` call both saved the model | Let autolog log the model and removed the manual call |

---

## 11. Lessons learned

- Scanning and testing before training saves compute and keeps vulnerable or broken code out of the pipeline.
- Chaining workflows with `workflow_run` makes training depend on a green CI result.
- Training runs on the CI runner, so each job installs its own libraries.
- Autolog can print a warning and carry on after an error, so later steps should confirm the model version really exists.
- Unity Catalog aliases replace the older stage system, and moving an alias is also the rollback method.
- An accuracy gate and a smoke test stop weak or broken models from reaching production.

---

## 12. Next steps

- Make the Streamlit app default to the same model name and tracking URI as the pipeline.
- Add a GitHub **environment** with a required reviewer so promotion needs approval.
- Wait for the new model version to reach status `READY` before setting the `candidate` alias.
- Version data with DVC and add a data validation step.
- Containerise the app, scan the image with Trivy and deploy it.
- Monitor accuracy and drift, and use alerts to trigger retraining.