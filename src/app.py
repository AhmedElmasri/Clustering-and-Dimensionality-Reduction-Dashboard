"""Streamlit application for the clustering and dimensionality reduction project."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import plotly.express as px

# Allow the app to be run with: streamlit run src/app.py
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import RAW_DATA_PATH, PROCESSED_OUTPUT_PATH, METRICS_PATH, CLUSTER_SUMMARY_PATH
from src.predict import predict_clusters, load_inference_artifacts


st.set_page_config(
    page_title="Clustering & Dimensionality Reduction",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data
def load_csv(path: str | Path) -> pd.DataFrame:
    """Cached CSV loader for Streamlit."""
    return pd.read_csv(path)


@st.cache_data
def load_metrics(path: str | Path) -> dict:
    """Cached metrics loader."""
    path = Path(path)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def show_project_overview() -> None:
    st.title("🏠 Clustering and Dimensionality Reduction Dashboard")
    st.write(
        "This app converts the original notebook workflow into an interactive dashboard. "
        "The project uses housing data, extracts date features, applies PCA to reduce dimensions, "
        "and compares KMeans, DBSCAN, and Agglomerative clustering."
    )

    metrics = load_metrics(METRICS_PATH)
    if metrics:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", metrics.get("dataset_shape", {}).get("rows", "-"))
        c2.metric("Original Columns", metrics.get("dataset_shape", {}).get("columns", "-"))
        c3.metric("KMeans Clusters", metrics.get("kmeans", {}).get("n_clusters_excluding_noise", "-"))

        st.subheader("PCA Explained Variance Ratio")
        st.write(metrics.get("pca_explained_variance_ratio", []))
    else:
        st.warning("Metrics were not found. Run `python run_pipeline.py` from the project root first.")


def show_cluster_visualization() -> None:
    st.header("Cluster Visualization")
    if not PROCESSED_OUTPUT_PATH.exists():
        st.warning("Clustered output was not found. Run `python run_pipeline.py` first.")
        return

    df = load_csv(PROCESSED_OUTPUT_PATH)
    cluster_option = st.selectbox(
        "Select clustering result",
        ["kmeans_cluster", "dbscan_cluster", "agglomerative_cluster"],
    )

    if cluster_option == "dbscan_cluster" and {"dbscan_component_1", "dbscan_component_2"}.issubset(df.columns):
        x_col, y_col = "dbscan_component_1", "dbscan_component_2"
        title_suffix = "Scaled PCA Components"
    else:
        x_col, y_col = "pca_component_1", "pca_component_2"
        title_suffix = "PCA Components"

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=cluster_option,
        hover_data=["price", "bedrooms", "bathrooms", "sqft_living", "city"],
        title=f"{cluster_option.replace('_', ' ').title()} on {title_suffix}",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Summary")
    if CLUSTER_SUMMARY_PATH.exists():
        st.dataframe(load_csv(CLUSTER_SUMMARY_PATH), use_container_width=True)
    else:
        st.info("Cluster summary is not available yet.")


def show_single_prediction_form() -> None:
    st.header("Single House Cluster Prediction")
    st.write("Enter one house record. The app will apply the saved PCA model and predict the KMeans cluster.")

    with st.form("single_prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            date = st.date_input("Date")
            price = st.number_input("Price", min_value=0.0, value=450000.0, step=10000.0)
            bedrooms = st.number_input("Bedrooms", min_value=0.0, value=3.0, step=1.0)
            bathrooms = st.number_input("Bathrooms", min_value=0.0, value=2.0, step=0.25)
            sqft_living = st.number_input("Sqft Living", min_value=0, value=1800, step=50)
        with c2:
            sqft_lot = st.number_input("Sqft Lot", min_value=0, value=7000, step=100)
            floors = st.number_input("Floors", min_value=0.0, value=1.0, step=0.5)
            waterfront = st.selectbox("Waterfront", [0, 1])
            view = st.number_input("View", min_value=0, max_value=4, value=0, step=1)
            condition = st.number_input("Condition", min_value=1, max_value=5, value=3, step=1)
        with c3:
            sqft_above = st.number_input("Sqft Above", min_value=0, value=1500, step=50)
            sqft_basement = st.number_input("Sqft Basement", min_value=0, value=0, step=50)
            yr_built = st.number_input("Year Built", min_value=1800, max_value=2100, value=1980, step=1)
            yr_renovated = st.number_input("Year Renovated", min_value=0, max_value=2100, value=0, step=1)

        submitted = st.form_submit_button("Predict Cluster")

    if submitted:
        record = pd.DataFrame(
            [
                {
                    "date": f"{date} 00:00:00",
                    "price": price,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "sqft_living": sqft_living,
                    "sqft_lot": sqft_lot,
                    "floors": floors,
                    "waterfront": waterfront,
                    "view": view,
                    "condition": condition,
                    "sqft_above": sqft_above,
                    "sqft_basement": sqft_basement,
                    "yr_built": yr_built,
                    "yr_renovated": yr_renovated,
                    # These fields are ignored by the pipeline but retained for schema compatibility.
                    "street": "Unknown",
                    "city": "Unknown",
                    "statezip": "Unknown",
                    "country": "USA",
                }
            ]
        )
        try:
            result = predict_clusters(record)
            cluster = int(result.loc[0, "predicted_kmeans_cluster"])
            st.success(f"Predicted KMeans Cluster: {cluster}")
            st.dataframe(result, use_container_width=True)
        except Exception as exc:
            st.error(str(exc))


def show_batch_prediction() -> None:
    st.header("Batch Prediction")
    st.write("Upload a CSV file with the same raw columns as the training dataset.")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is None:
        st.info("You can use `data/raw/clustring_and_dim_red.csv` as a reference schema.")
        return

    df = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Data Preview")
    st.dataframe(df.head(), use_container_width=True)

    if st.button("Predict Clusters for Uploaded File"):
        try:
            result = predict_clusters(df)
            st.success("Batch prediction completed.")
            st.dataframe(result.head(), use_container_width=True)
            st.download_button(
                "Download Predictions CSV",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="cluster_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(str(exc))


def main() -> None:
    try:
        load_inference_artifacts()
    except Exception:
        st.sidebar.warning("Model artifacts are missing. Run `python run_pipeline.py` first.")

    page = st.sidebar.radio(
        "Navigation",
        ["Overview", "Visualization", "Single Prediction", "Batch Prediction"],
    )

    if page == "Overview":
        show_project_overview()
    elif page == "Visualization":
        show_cluster_visualization()
    elif page == "Single Prediction":
        show_single_prediction_form()
    else:
        show_batch_prediction()


if __name__ == "__main__":
    main()
