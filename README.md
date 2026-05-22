# Clustering and Dimensionality Reduction Pipeline

## Project Overview

This project converts the original Jupyter Notebook workflow into a clean, modular, production-style machine learning pipeline.

The project uses a housing dataset and applies an unsupervised machine learning workflow:

1. Load raw housing data.
2. Extract date-based features from the `date` column.
3. Remove text/high-cardinality fields not used in the original notebook model.
4. Apply Principal Component Analysis (PCA) to reduce the feature space to two components.
5. Train and compare clustering approaches:
   - KMeans clustering
   - DBSCAN clustering on scaled PCA features for a fast reusable pipeline
   - Agglomerative hierarchical clustering
6. Save model artifacts, evaluation reports, visualizations, and cluster assignments.
7. Provide a Streamlit dashboard for visualization and KMeans cluster prediction.

The main notebook logic was preserved and reorganized into reusable Python modules.

## Dataset Description

The raw dataset is located at:

```text
data/raw/clustring_and_dim_red.csv
```

The dataset contains house-related attributes, including:

- `date`
- `price`
- `bedrooms`
- `bathrooms`
- `sqft_living`
- `sqft_lot`
- `floors`
- `waterfront`
- `view`
- `condition`
- `sqft_above`
- `sqft_basement`
- `yr_built`
- `yr_renovated`
- `street`
- `city`
- `statezip`
- `country`

The original notebook extracts year, month, day, hour, minute, and second from the `date` column, then removes non-numeric location/text fields before PCA and clustering.

## Project Structure

```text
clustering_dimensionality_reduction_pipeline/
│
├── data/
│   └── raw/
│       └── clustring_and_dim_red.csv
│
├── notebooks/
│   └── clustering-and-dimensionality-reduction.ipynb
│
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train.py
│   └── visualization.py
│
├── models/
│   ├── kmeans_model.joblib
│   ├── pca_model.joblib
│   └── model_metadata.json
│
├── outputs/
│   ├── figures/
│   │   ├── correlation_heatmap.png
│   │   ├── hierarchical_dendrogram_sample.png
│   │   ├── pca_agglomerative_clusters.png
│   │   ├── pca_kmeans_clusters.png
│   │   └── tsne_dbscan_clusters.png
│   │
│   ├── reports/
│   │   ├── clustered_data.csv
│   │   ├── cluster_summary.csv
│   │   └── metrics.json
│   │
│   └── predictions/
│
├── run_pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation Steps

From the project root folder, create and activate a virtual environment.

### Windows PowerShell

```bash
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Run the Pipeline

Run the complete pipeline from the project root:

```bash
python run_pipeline.py
```

This command will:

- Load the raw dataset.
- Preprocess the data.
- Apply PCA.
- Train KMeans, DBSCAN, and Agglomerative clustering models.
- Save model artifacts in `models/`.
- Save reports in `outputs/reports/`.
- Save figures in `outputs/figures/`.

## How to Run the Streamlit App

After running the pipeline, start the Streamlit app:

```bash
streamlit run src/app.py
```

The app includes:

- Project overview
- PCA cluster visualizations
- Single-record KMeans cluster prediction
- Batch CSV cluster prediction

## Expected Outputs

After running `python run_pipeline.py`, the following files should be created:

### Model Artifacts

```text
models/pca_model.joblib
models/kmeans_model.joblib
models/model_metadata.json
```

### Reports

```text
outputs/reports/clustered_data.csv
outputs/reports/cluster_summary.csv
outputs/reports/metrics.json
```

### Figures

```text
outputs/figures/correlation_heatmap.png
outputs/figures/pca_kmeans_clusters.png
outputs/figures/scaled_pca_dbscan_clusters.png
outputs/figures/pca_agglomerative_clusters.png
outputs/figures/hierarchical_dendrogram_sample.png
```

## Notes

- KMeans is the primary saved inference model because it supports `.predict()` for new data.
- DBSCAN and Agglomerative clustering are included for analysis and visualization. DBSCAN is applied on scaled PCA features in this production pipeline to keep execution fast and reusable from the command line while preserving the reduced-space clustering idea.
- The pipeline preserves the main notebook logic while improving organization, reproducibility, and usability.
