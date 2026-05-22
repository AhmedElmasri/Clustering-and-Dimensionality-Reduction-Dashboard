"""Inference utilities for assigning KMeans clusters to new records."""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd

from .config import PCA_MODEL_PATH, KMEANS_MODEL_PATH, METADATA_PATH
from .preprocessing import preprocess_new_data


def load_inference_artifacts(
    pca_path: str | Path = PCA_MODEL_PATH,
    kmeans_path: str | Path = KMEANS_MODEL_PATH,
    metadata_path: str | Path = METADATA_PATH,
):
    """Load PCA, KMeans, and metadata required for inference."""
    pca_path = Path(pca_path)
    kmeans_path = Path(kmeans_path)
    metadata_path = Path(metadata_path)

    missing = [str(p) for p in [pca_path, kmeans_path, metadata_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts. Run `python run_pipeline.py` first. Missing: " + ", ".join(missing)
        )

    pca = joblib.load(pca_path)
    kmeans = joblib.load(kmeans_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pca, kmeans, metadata


def predict_clusters(df: pd.DataFrame) -> pd.DataFrame:
    """Predict KMeans clusters for new raw records."""
    pca, kmeans, metadata = load_inference_artifacts()
    feature_columns = metadata["feature_columns"]

    processed = preprocess_new_data(df, feature_columns)
    pca_data = pca.transform(processed)
    clusters = kmeans.predict(pca_data)

    result = df.copy()
    result["pca_component_1"] = pca_data[:, 0]
    result["pca_component_2"] = pca_data[:, 1]
    result["predicted_kmeans_cluster"] = clusters
    return result
