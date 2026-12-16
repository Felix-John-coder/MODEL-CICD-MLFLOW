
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

MODEL_NAME = "iris-classifier"
EXPERIMENT_NAME = "iris-classification"

def train_model():
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000"
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.autolog()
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

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_metric("accuracy", accuracy)

        
        mlflow.sklearn.log_model(
            sk_model=model,
            name="iris_model",
            registered_model_name=MODEL_NAME,
            input_example=X_test[:2],
            skops_trusted_types=[
                "sklearn.tree._tree.Tree"
            ]
        )

        client = MlflowClient()

        # Identify the model version created by this run.
        versions = client.search_model_versions(
            f"name='{MODEL_NAME}'"
        )

        matching = [
            version for version in versions
            if version.run_id == run.info.run_id
        ]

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
