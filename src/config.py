"""Project configuration and path definitions."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

RAW_DATA_PATH = RAW_DATA_DIR / "clustring_and_dim_red.csv"
PROCESSED_OUTPUT_PATH = REPORTS_DIR / "clustered_data.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CLUSTER_SUMMARY_PATH = REPORTS_DIR / "cluster_summary.csv"

PCA_MODEL_PATH = MODELS_DIR / "pca_model.joblib"
KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Main notebook settings preserved in modular form.
N_COMPONENTS = 2
N_CLUSTERS = 4
TSNE_RANDOM_STATE = 42
DBSCAN_EPS = 0.6
DBSCAN_MIN_SAMPLES = 20
RANDOM_STATE = 42

DROP_COLUMNS = ["date", "street", "statezip", "city", "country"]
DATE_COLUMN = "date"
