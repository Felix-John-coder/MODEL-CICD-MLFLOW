import os

import mlflow
import pandas as pd
import streamlit as st

# Keep these aligned with src/train.py and src/promote.py.
# Every value can be overridden with an environment variable.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "databricks")
REGISTRY_URI = os.getenv("MLFLOW_REGISTRY_URI", "databricks-uc")
REGISTERED_MODEL = os.getenv(
    "MLFLOW_REGISTERED_MODEL", "workspace.default.iris_flower_classifier"
)
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "production")

FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
CLASS_NAMES = ["setosa", "versicolor", "virginica"]


def load_databricks_credentials():
    """Use environment variables, or fall back to Streamlit secrets
    (for example on Streamlit Community Cloud)."""
    for key in ("DATABRICKS_HOST", "DATABRICKS_TOKEN"):
        if not os.getenv(key):
            try:
                if key in st.secrets:
                    os.environ[key] = st.secrets[key]
            except Exception:
                pass  # no secrets file: rely on environment variables


@st.cache_resource
def load_production_model():
    """Load the model currently assigned to the production alias."""
    load_databricks_credentials()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(REGISTRY_URI)
    model_uri = f"models:/{REGISTERED_MODEL}@{MODEL_ALIAS}"
    return mlflow.pyfunc.load_model(model_uri)


st.set_page_config(page_title="Iris Model Tester", page_icon="🌸", layout="centered")
st.title("Iris Classifier")
st.write(
    "Enter flower measurements and send them to the model currently assigned "
    "to the MLflow production alias."
)

with st.sidebar:
    st.subheader("Model configuration")
    st.caption(f"Tracking server: {TRACKING_URI}")
    st.caption(f"Registry: {REGISTRY_URI}")
    st.caption(f"Registered model: {REGISTERED_MODEL}")
    st.caption(f"Alias: {MODEL_ALIAS}")
    st.info("The app loads the model from MLflow; it does not train a new model.")

try:
    model = load_production_model()
    st.success("Production model loaded successfully.")
except Exception as exc:
    st.error("Could not load the production model from MLflow.")
    st.code(
        "Check that DATABRICKS_HOST and DATABRICKS_TOKEN are set, the registered "
        "model exists, and the production alias is assigned (run the promote "
        "workflow by pushing a v* tag)."
    )
    st.exception(exc)
    st.stop()

st.subheader("Flower measurements")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input(
        "Sepal length (cm)", min_value=0.0, max_value=10.0,
        value=5.1, step=0.1, format="%.1f"
    )
    petal_length = st.number_input(
        "Petal length (cm)", min_value=0.0, max_value=10.0,
        value=1.4, step=0.1, format="%.1f"
    )
with col2:
    sepal_width = st.number_input(
        "Sepal width (cm)", min_value=0.0, max_value=10.0,
        value=3.5, step=0.1, format="%.1f"
    )
    petal_width = st.number_input(
        "Petal width (cm)", min_value=0.0, max_value=10.0,
        value=0.2, step=0.1, format="%.1f"
    )

if st.button("Predict flower species", type="primary", width="stretch"):
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURES,
    ).astype("float64")

    try:
        prediction = model.predict(input_data)
        predicted_class = int(prediction[0])

        if predicted_class not in range(len(CLASS_NAMES)):
            st.error(f"The model returned an unexpected class value: {predicted_class}")
        else:
            st.subheader("Prediction")
            st.success(f"Predicted species: **{CLASS_NAMES[predicted_class]}**")
            st.caption(f"Model output: {predicted_class}")
            with st.expander("View submitted input"):
                st.dataframe(input_data, width="stretch", hide_index=True)
    except Exception as exc:
        st.error("Prediction failed.")
        st.exception(exc)

st.divider()
st.caption("Demo interface for the Iris MLflow model. Predictions depend on the model version assigned to the production alias.")