# The data set used in this example is from http://archive.ics.uci.edu/ml/datasets/Wine+Quality
# P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis.
# Modeling wine preferences by data mining from physicochemical properties. In Decision Support Systems, Elsevier, 47(4):547-553, 2009.

import argparse
import logging
from urllib.parse import urlparse

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)
DEFAULT_DATA = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"


def eval_metrics(actual, pred):
    return (
        np.sqrt(mean_squared_error(actual, pred)),
        mean_absolute_error(actual, pred),
        r2_score(actual, pred),
    )


def train(data, alpha=0.5, l1_ratio=0.5):
    """Fit and return one experiment with a deterministic, held-out split."""
    if "quality" not in data or data.empty:
        raise ValueError("Expected a non-empty dataset with a quality target column.")
    if alpha < 0 or not 0 <= l1_ratio <= 1:
        raise ValueError("alpha must be nonnegative and l1_ratio between zero and one")
    features = data.drop(columns=["quality"])
    target = data["quality"]
    train_x, test_x, train_y, test_y = train_test_split(
        features, target, test_size=0.25, random_state=40
    )
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
    model.fit(train_x, train_y)
    rmse, mae, r2 = eval_metrics(test_y, model.predict(test_x))
    return model, train_x, {"rmse": float(rmse), "mae": float(mae), "r2": float(r2)}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the wine-quality MLflow example")
    parser.add_argument("alpha", type=float, nargs="?", default=0.5)
    parser.add_argument("l1_ratio", type=float, nargs="?", default=0.5)
    parser.add_argument("--data", default=DEFAULT_DATA, help="Local or HTTPS semicolon-separated CSV")
    parser.add_argument("--tracking-uri", help="Optional override; otherwise use MLflow configuration")
    parser.add_argument("--register-model", help="Opt-in registered model name for compatible backends")
    args = parser.parse_args(argv)

    # Select tracking before starting the run; no hard-coded external host.
    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    scheme = urlparse(mlflow.get_tracking_uri()).scheme
    if args.register_model and scheme in ("", "file"):
        parser.error("Model registration requires a registry-capable MLflow backend")
    try:
        data = pd.read_csv(args.data, sep=";")
    except Exception:
        logger.exception("Unable to load wine-quality CSV")
        raise
    model, train_x, metrics = train(data, args.alpha, args.l1_ratio)
    with mlflow.start_run():
        mlflow.log_param("alpha", args.alpha)
        mlflow.log_param("l1_ratio", args.l1_ratio)
        mlflow.log_param("split_seed", 40)
        mlflow.log_param("source_rows", len(data))
        for key, value in metrics.items():
            mlflow.log_metric(key, value)
        signature = infer_signature(train_x, model.predict(train_x))
        log_kwargs = {"signature": signature}
        if args.register_model:
            log_kwargs["registered_model_name"] = args.register_model
        mlflow.sklearn.log_model(model, "model", **log_kwargs)
    print(metrics)
    return metrics


if __name__ == "__main__":
    main()
