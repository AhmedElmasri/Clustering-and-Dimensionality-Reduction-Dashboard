"""Training pipeline for clustering and dimensionality reduction."""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import (
    RAW_DATA_PATH,
    MODELS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    PREDICTIONS_DIR,
    PCA_MODEL_PATH,
    KMEANS_MODEL_PATH,
    METADATA_PATH,
    PROCESSED_OUTPUT_PATH,
    METRICS_PATH,
    CLUSTER_SUMMARY_PATH,
    N_COMPONENTS,
    N_CLUSTERS,
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    RANDOM_STATE,
)
from .data_loader import load_raw_data
from .preprocessing import preprocess_data
from .evaluate import calculate_clustering_metrics, save_metrics, build_cluster_summary
from .visualization import save_correlation_heatmap, save_pca_scatter, save_dendrogram


def run_training_pipeline(raw_data_path: str | Path = RAW_DATA_PATH) -> dict:
    """Run the complete ML workflow from raw data to saved outputs."""
    for path in [MODELS_DIR, FIGURES_DIR, REPORTS_DIR, PREDICTIONS_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(raw_data_path)
    features_df, feature_columns = preprocess_data(raw_df)

    # Dimensionality reduction: same PCA setup as the notebook.
    pca = PCA(n_components=N_COMPONENTS)
    pca_data = pca.fit_transform(features_df)

    # KMeans clustering: primary model because it supports prediction for new records.
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    kmeans_labels = kmeans.fit_predict(pca_data)

    # DBSCAN clustering branch.
    # The notebook applied DBSCAN after t-SNE. To keep this command-line pipeline
    # fast and deterministic, DBSCAN is applied on scaled PCA components. Scaling
    # keeps the original eps=0.6 setting meaningful in the reduced 2D space.
    dbscan_input = StandardScaler().fit_transform(pca_data)
    dbscan = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    dbscan_labels = dbscan.fit_predict(dbscan_input)

    # Hierarchical clustering branch preserved from the notebook.
    agglomerative = AgglomerativeClustering(n_clusters=N_CLUSTERS)
    agglomerative_labels = agglomerative.fit_predict(pca_data)

    output_df = raw_df.copy()
    output_df["pca_component_1"] = pca_data[:, 0]
    output_df["pca_component_2"] = pca_data[:, 1]
    output_df["kmeans_cluster"] = kmeans_labels
    output_df["dbscan_component_1"] = dbscan_input[:, 0]
    output_df["dbscan_component_2"] = dbscan_input[:, 1]
    output_df["dbscan_cluster"] = dbscan_labels
    output_df["agglomerative_cluster"] = agglomerative_labels
    output_df.to_csv(PROCESSED_OUTPUT_PATH, index=False)

    cluster_summary = build_cluster_summary(output_df, "kmeans_cluster")
    cluster_summary.to_csv(CLUSTER_SUMMARY_PATH, index=False)

    # Reports and figures.
    save_correlation_heatmap(features_df, FIGURES_DIR / "correlation_heatmap.png")
    save_pca_scatter(pca_data, kmeans_labels, FIGURES_DIR / "pca_kmeans_clusters.png", "KMeans Clusters on PCA Components")
    save_pca_scatter(dbscan_input, dbscan_labels, FIGURES_DIR / "scaled_pca_dbscan_clusters.png", "DBSCAN Clusters on Scaled PCA Components")
    save_pca_scatter(pca_data, agglomerative_labels, FIGURES_DIR / "pca_agglomerative_clusters.png", "Agglomerative Clusters on PCA Components")
    save_dendrogram(pca_data, FIGURES_DIR / "hierarchical_dendrogram_sample.png")

    metrics = {
        "dataset_shape": {"rows": int(raw_df.shape[0]), "columns": int(raw_df.shape[1])},
        "feature_columns": feature_columns,
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "kmeans": calculate_clustering_metrics(pca_data, kmeans_labels),
        "dbscan": calculate_clustering_metrics(dbscan_input, dbscan_labels),
        "agglomerative": calculate_clustering_metrics(pca_data, agglomerative_labels),
    }
    save_metrics(metrics, METRICS_PATH)

    # Save reusable inference artifacts.
    joblib.dump(pca, PCA_MODEL_PATH)
    joblib.dump(kmeans, KMEANS_MODEL_PATH)

    metadata = {
        "raw_data_file": str(Path(raw_data_path).name),
        "feature_columns": feature_columns,
        "n_components": N_COMPONENTS,
        "n_clusters": N_CLUSTERS,
        "primary_model": "KMeans after PCA",
        "notes": "DBSCAN and AgglomerativeClustering are included for analysis. KMeans is saved for inference because it supports predict().",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=4), encoding="utf-8")

    return metrics


if __name__ == "__main__":
    results = run_training_pipeline()
    print(json.dumps(results, indent=4))
