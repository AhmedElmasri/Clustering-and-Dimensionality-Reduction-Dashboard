"""Evaluation utilities for unsupervised clustering models."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


def _valid_for_cluster_metrics(labels: np.ndarray) -> bool:
    """Return True when labels contain a valid number of clusters for metrics."""
    unique_labels = set(labels.tolist())
    unique_labels.discard(-1)  # DBSCAN noise label
    return 1 < len(unique_labels) < len(labels)


def calculate_clustering_metrics(data_2d: np.ndarray, labels: np.ndarray) -> dict[str, float | int | None]:
    """Calculate common clustering quality metrics when valid."""
    labels = np.asarray(labels)
    metrics: dict[str, float | int | None] = {
        "n_samples": int(len(labels)),
        "n_clusters_excluding_noise": int(len(set(labels.tolist()) - {-1})),
        "noise_points": int((labels == -1).sum()),
        "silhouette_score": None,
        "davies_bouldin_score": None,
        "calinski_harabasz_score": None,
    }

    if _valid_for_cluster_metrics(labels):
        metrics["silhouette_score"] = float(silhouette_score(data_2d, labels))
        metrics["davies_bouldin_score"] = float(davies_bouldin_score(data_2d, labels))
        metrics["calinski_harabasz_score"] = float(calinski_harabasz_score(data_2d, labels))

    return metrics


def save_metrics(metrics: dict, output_path: str | Path) -> None:
    """Save metrics as a JSON report."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=4), encoding="utf-8")


def build_cluster_summary(df: pd.DataFrame, cluster_column: str) -> pd.DataFrame:
    """Create summary statistics by cluster for key housing features."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    numeric_cols = [col for col in numeric_cols if col != cluster_column]
    summary = df.groupby(cluster_column)[numeric_cols].agg(["count", "mean", "median"]).round(3)
    summary.columns = ["_".join(col).strip() for col in summary.columns.to_flat_index()]
    return summary.reset_index()
