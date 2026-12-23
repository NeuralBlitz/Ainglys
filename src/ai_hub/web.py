import streamlit as st
import requests
import os

import pandas as pd
import json
from typing import List, Dict, Any

from ai_hub.dashboard_training import parse_supervised_upload, safe_training_api_base, MAX_UPLOAD_BYTES

from ai_hub.dashboard_transport import DashboardSession

API_BASE = safe_training_api_base(os.environ.get("AI_HUB_API_URL", "http://localhost:8000"))
_api_session = DashboardSession(API_BASE, os.environ.get("AI_HUB_API_KEY", ""))

st.set_page_config(page_title="AI Hub", page_icon="🤖", layout="wide")


def check_api():
    """Check if API is running."""
    try:
        response = _api_session.get(f"{API_BASE}/health", timeout=2)
        return response.status_code == 200
    except:
        return False


def train_model(input_dim: int, hidden_dim: int, output_dim: int, epochs: int):
    """Train a model via API."""
    response = _api_session.post(
        f"{API_BASE}/train",
        json={
            "input_dim": input_dim,
            "hidden_dim": hidden_dim,
            "output_dim": output_dim,
            "epochs": epochs,
        },
    )
    return response.json()


def train_supervised_model(dataset):
    """Train on validated uploaded data; do not follow cross-host redirects."""
    api_key = os.environ.get("AI_HUB_API_KEY", "")
    if len(api_key) < 32:
        raise ValueError("Configure AI_HUB_API_KEY before submitting training data")
    response = _api_session.post(
        f"{safe_training_api_base(API_BASE)}/train/supervised",
        json=dataset.model_dump(),
        headers={"X-API-Key": api_key},
        timeout=(10, 180),
        allow_redirects=False,
    )
    response.raise_for_status()
    return response.json()


def predict(data: List[List[float]]):
    """Make predictions via API."""
    response = _api_session.post(f"{API_BASE}/predict", json={"data": data})
    return response.json()


def get_models():
    """Get list of models."""
    response = _api_session.get(f"{API_BASE}/models")
    return response.json()


def save_model(name: str):
    """Save model."""
    response = _api_session.post(f"{API_BASE}/save", json={"model_name": name})
    return response.json()


def load_model(name: str):
    """Load model."""
    response = _api_session.post(f"{API_BASE}/load/{name}")
    return response.json()


def delete_model(name: str):
    """Delete model."""
    response = _api_session.delete(f"{API_BASE}/models/{name}")
    return response.json()


def get_status():
    """Get API status."""
    response = _api_session.get(f"{API_BASE}/status")
    return response.json()


def main():
    st.title("🤖 AI Hub - Web Interface")

    api_running = check_api()

    if not api_running:
        st.error("⚠️ API is not running. Please start it with: `ai-hub api start`")
        st.code("ai-hub api start", language="bash")
        return

    st.success("✅ API Connected")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🎯 Demo Train", "📊 Supervised Dataset", "🔮 Predict", "💾 Models"]
    )

    with tab1:
        st.header("Train a Model")

        col1, col2 = st.columns(2)

        with col1:
            input_dim = st.number_input("Input Dimension", min_value=1, value=128)
            hidden_dim = st.number_input("Hidden Dimension", min_value=1, value=256)

        with col2:
            output_dim = st.number_input("Output Dimension", min_value=1, value=10)
            epochs = st.number_input("Epochs", min_value=1, value=10)

        if st.button("Train Model", type="primary"):
            with st.spinner("Training..."):
                result = train_model(input_dim, hidden_dim, output_dim, epochs)

                if result.get("status") == "trained":
                    st.success("Training complete! 🎉")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Final Loss", f"{result['training']['final_loss']:.4f}")
                    col2.metric("Accuracy", f"{result['evaluation']['accuracy']:.2%}")
                    col3.metric("Epochs", result["training"]["epochs"])
                else:
                    st.error(f"Training failed: {result}")

    with tab2:
        st.header("Supervised training with held-out validation")
        st.caption(
            "Train on a labeled numeric JSON dataset. Records are split "
            "by class into disjoint training and validation sets. This does "
            "not establish performance on independent, grouped, or time-series data."
        )
        uploaded = st.file_uploader(
            "Upload JSON: features, labels, and optional training settings",
            type=["json"],
            key="supervised_upload",
        )
        if uploaded is not None:
            try:
                if uploaded.size > MAX_UPLOAD_BYTES:
                    raise ValueError("Uploaded JSON exceeds the 1 MB limit")
                request = parse_supervised_upload(uploaded.getvalue())
                classes = len(set(request.labels))
                cols = st.columns(3)
                cols[0].metric("Samples", len(request.labels))
                cols[1].metric("Features", len(request.features[0]))
                cols[2].metric("Classes", classes)
                st.caption(
                    f"Validation fraction: {request.validation_fraction:.0%} "
                    f"· Seed: {request.seed} · Epochs: {request.epochs}"
                )
                if st.button("Train on uploaded dataset", type="primary"):
                    with st.spinner("Training and evaluating held-out records..."):
                        try:
                            result = train_supervised_model(request)
                            if result.get("status") != "trained":
                                raise ValueError("Training did not produce a usable model")
                            st.success("Training complete; held-out validation measured")
                            meta = result["dataset"]
                            validation = result["validation"]
                            metrics = st.columns(4)
                            metrics[0].metric("Train records", meta["training_samples"])
                            metrics[1].metric("Holdout records", meta["validation_samples"])
                            metrics[2].metric("Holdout accuracy", f"{validation['accuracy']:.2%}")
                            metrics[3].metric(
                                "Cross-entropy", f"{validation['cross_entropy']:.4f}"
                            )
                            st.info(
                                "These are held-out metrics on the uploaded dataset, "
                                "not proof of independent real-world performance."
                            )
                        except (requests.exceptions.RequestException, ValueError, KeyError) as error:
                            st.error(f"Supervised training failed: {error}")
            except ValueError as error:
                st.error(f"Dataset validation failed: {error}")

    with tab3:
        st.header("Make Predictions")

        status = get_status()

        if not status.get("trained"):
            st.warning("No trained model. Please train a model first.")
        else:
            st.info(f"Model ready: {status.get('model_loaded', False)}")

            num_samples = st.number_input(
                "Number of samples", min_value=1, max_value=10, value=1
            )
            input_dim = st.number_input("Input dimension", min_value=1, value=128)

            data = []
            for i in range(num_samples):
                cols = st.columns(min(input_dim, 8))
                row = []
                for j in range(min(input_dim, 8)):
                    val = cols[j].number_input(
                        f"Sample {i + 1}, Feature {j + 1}", value=0.0, key=f"s{i}_f{j}"
                    )
                    row.append(val)
                if input_dim > 8:
                    row.extend([0.0] * (input_dim - 8))
                data.append(row)

            if st.button("Predict", type="primary"):
                with st.spinner("Predicting..."):
                    result = predict(data)

                    if "predictions" in result:
                        st.success("Predictions complete! 🎉")

                        df = pd.DataFrame(
                            {
                                "Sample": range(len(result["predictions"])),
                                "Prediction": result["predictions"],
                                "Confidence": [
                                    f"{max(p):.2%}" for p in result["probabilities"]
                                ],
                            }
                        )
                        st.table(df)
                    else:
                        st.error(f"Prediction failed: {result}")

    with tab4:
        st.header("Model Management")

        if st.button("🔄 Refresh Models"):
            st.rerun()

        result = get_models()

        if result["count"] > 0:
            models_data = []
            for model in result["models"]:
                md = model.get("metadata", {})
                models_data.append(
                    {
                        "Name": model["name"],
                        "Input Dim": md.get("input_dim", "N/A"),
                        "Hidden Dim": md.get("hidden_dim", "N/A"),
                        "Output Dim": md.get("output_dim", "N/A"),
                    }
                )

            df = pd.DataFrame(models_data)
            st.table(df)

            col1, col2 = st.columns(2)

            with col1:
                model_name = st.text_input("Model name to save")
                if st.button("💾 Save Current Model"):
                    if model_name:
                        result = save_model(model_name)
                        st.success(f"Model saved: {result.get('model_path')}")
                    else:
                        st.error("Please enter a model name")

            with col2:
                load_name = st.selectbox(
                    "Model to load", [m["name"] for m in result["models"]]
                )
                if st.button("📂 Load Model"):
                    result = load_model(load_name)
                    st.success(f"Model loaded: {result.get('model_name')}")

            delete_name = st.selectbox(
                "Model to delete", [m["name"] for m in result["models"]]
            )
            if st.button("🗑️ Delete Model", type="primary"):
                result = delete_model(delete_name)
                st.success(f"Model deleted: {result.get('status')}")
                st.rerun()
        else:
            st.info("No saved models. Train and save a model to see it here.")

    st.divider()
    st.caption("AI Hub - Unified ML Platform | Use `ai-hub --help` for CLI commands")


if __name__ == "__main__":
    main()
