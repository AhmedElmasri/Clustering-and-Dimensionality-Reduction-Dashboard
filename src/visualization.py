"""Visualization helpers for EDA and clustering outputs."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.cluster.hierarchy as sch


def save_correlation_heatmap(features: pd.DataFrame, output_path: str | Path) -> None:
    """Save a correlation heatmap for the numeric feature matrix."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(18, 10))
    sns.heatmap(features.corr(), annot=True, cmap="Blues", annot_kws={"fontsize": 8})
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_pca_scatter(pca_data: np.ndarray, labels: np.ndarray, output_path: str | Path, title: str) -> None:
    """Save a 2D PCA/t-SNE scatter plot with cluster labels."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = pd.DataFrame(
        {
            "component_1": pca_data[:, 0],
            "component_2": pca_data[:, 1],
            "cluster": labels.astype(str),
        }
    )
    plt.figure(figsize=(14, 8))
    sns.scatterplot(data=plot_df, x="component_1", y="component_2", hue="cluster", palette="Set2", s=45)
    plt.title(title)
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.legend(title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_dendrogram(pca_data: np.ndarray, output_path: str | Path, max_points: int = 500) -> None:
    """Save a dendrogram using a sample of PCA component 1, matching the notebook approach."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    values = pca_data[:, 0]
    if len(values) > max_points:
        values = values[:max_points]

    plt.figure(figsize=(14, 7))
    sch.dendrogram(sch.linkage(np.reshape(values, (len(values), 1)), method="ward"))
    plt.title("Hierarchical Clustering Dendrogram Sample")
    plt.xlabel("Sample Index")
    plt.ylabel("Ward Distance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
