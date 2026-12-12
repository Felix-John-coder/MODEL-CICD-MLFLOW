
import os
import sys

import mlflow
import numpy as np
from mlflow import MlflowClient

MODEL_NAME = "iris-classifier"


def promote_model():

    # Configure MLflow tracking server.
    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://127.0.0.1:5000"
    )

    mlflow.set_tracking_uri(tracking_uri)

    # Initialize registry client.
    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    print(f"Connected to MLflow: {tracking_uri}")

    # Retrieve candidate model.
    try:
        candidate = client.get_model_version_by_alias(
            MODEL_NAME,
            "candidate"
        )

    except Exception as exc:
        raise RuntimeError(
            "No candidate model is available for promotion"
        ) from exc

    version = candidate.version

    print(f"Candidate model version: {version}")

    # Load candidate model.
    model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{version}"
    )

    # Prepare NumPy input matching the model signature.
    sample_input = np.array(
        [[5.1, 3.5, 1.4, 0.2]],
        dtype=np.float64
    )

    # Run inference smoke test.
    prediction = model.predict(sample_input)

    if len(prediction) != 1:
        raise RuntimeError(
            "Model inference smoke test failed"
        )

    print(f"Model prediction: {prediction}")

    # Promote validated model.
    client.set_registered_model_alias(
        MODEL_NAME,
        "production",
        version
    )

    # Record promotion metadata.
    client.set_model_version_tag(
        MODEL_NAME,
        version,
        "promotion_status",
        "production"
    )

    print("-----------------------------------")
    print(f"Promoted {MODEL_NAME} version {version}")
    print("Production alias updated successfully.")
    print("-----------------------------------")


if __name__ == "__main__":

    try:
        promote_model()

    except Exception as exc:
        print(f"Promotion failed: {exc}")
        sys.exit(1)
