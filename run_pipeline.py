"""Command-line entry point for running the full ML pipeline."""
from src.train import run_training_pipeline


if __name__ == "__main__":
    metrics = run_training_pipeline()
    print("Pipeline completed successfully.")
    print("Key metrics:")
    for model_name in ["kmeans", "dbscan", "agglomerative"]:
        model_metrics = metrics.get(model_name, {})
        print(f"- {model_name}: {model_metrics}")
