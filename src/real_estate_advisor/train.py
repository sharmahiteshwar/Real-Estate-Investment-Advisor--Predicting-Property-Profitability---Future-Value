from __future__ import annotations

import argparse
import json

import joblib
import pandas as pd

from real_estate_advisor.config import DATA_PATH, MODEL_PATH
from real_estate_advisor.modeling import train_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train real estate investment advisor models.")
    parser.add_argument("--data", default=str(DATA_PATH), help="Path to raw CSV data.")
    parser.add_argument("--output", default=str(MODEL_PATH), help="Path for the trained model bundle.")
    parser.add_argument("--sample", type=int, default=60000, help="Optional row sample for faster local training.")
    parser.add_argument("--mlflow", action="store_true", help="Log metrics and artifacts to local MLflow tracking.")
    args = parser.parse_args()

    raw = pd.read_csv(args.data)
    if args.sample and len(raw) > args.sample:
        raw = raw.sample(args.sample, random_state=42)

    result = train_models(raw)
    output_path = MODEL_PATH if args.output == str(MODEL_PATH) else args.output
    joblib.dump(result.bundle, output_path)
    if args.mlflow:
        _log_mlflow(result.bundle, output_path)
    print(json.dumps(result.metrics, indent=2))


def _log_mlflow(bundle: dict, model_path) -> None:
    try:
        import mlflow
    except ImportError:
        print("MLflow is not installed; skipping experiment logging.")
        return

    mlflow.set_experiment("real-estate-investment-advisor")
    with mlflow.start_run(run_name="model-comparison"):
        for name, value in bundle["metrics"].items():
            mlflow.log_metric(name, value)
        mlflow.log_param("best_regression_model", bundle["leaderboard"]["regression"][0]["model"])
        mlflow.log_param("best_classification_model", bundle["leaderboard"]["classification"][0]["model"])
        mlflow.log_dict(bundle["leaderboard"], "leaderboard.json")
        mlflow.log_artifact(str(model_path))


if __name__ == "__main__":
    main()
