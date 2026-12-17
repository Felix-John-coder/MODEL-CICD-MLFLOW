import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Databricks (Unity Catalog) needs catalog.schema.model
MODEL_NAME = "workspace.default.iris_flower_classifier"
# Databricks needs a full workspace path
EXPERIMENT_NAME = "/Users/aghedofelix13@gmail.com/iris-classification"


def train_model():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "databricks")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    # Autolog records parameters, training metrics and the model,
    # and registers the model in the registry
    mlflow.sklearn.autolog(
        log_models=True,
        log_input_examples=True,
        registered_model_name=MODEL_NAME
    )

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
        stratify=iris.target
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    with mlflow.start_run() as run:
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)

        # Log the test score under a clear name
        mlflow.log_metric("test_accuracy", accuracy)

        # Find the model version that autolog registered for this run
        client = MlflowClient()
        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        matching = [v for v in versions if v.run_id == run.info.run_id]

        if not matching:
            raise RuntimeError("Registered model version not found")

        version = matching[0].version

        # Candidate is the pre-production model reference.
        client.set_registered_model_alias(
            MODEL_NAME,
            "candidate",
            version
        )

        print(f"Run ID: {run.info.run_id}")
        print(f"Model version: {version}")
        print(f"Model accuracy: {accuracy:.4f}")
        print("Model registered successfully.")


if __name__ == "__main__":
    train_model()