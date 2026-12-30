# MLflow wine-quality experiment

A compact historical regression example: fit ElasticNet to physicochemical wine-quality features, evaluate a deterministic held-out split, and log hyperparameters, RMSE, MAE, R² and a model signature using MLflow. The dataset attribution is preserved in [app.py](app.py).

## Run

Install dependencies in an isolated environment compatible with the pinned MLflow version.

```bash
python -m pip install -r requirements.txt
python app.py 0.5 0.5
python app.py --data /path/to/winequality-red.csv
python -m unittest discover -s tests -q
```

The arguments are ElasticNet alpha and L1 ratio. By default the dataset downloads from a public MLflow example repository; use `--data` to supply a local semicolon-separated CSV. The test suite uses synthetic data and does not contact external services. No model-quality benchmark is claimed.

## Tracking boundary

The script defaults to MLflow's configured tracking backend; use `--tracking-uri file:///absolute/path/to/local-runs` for explicit local tracking. To use an authorized remote service, supply its URI and credentials via environment variables or your credential manager; never save tokens in Git. Registration is opt-in through `--register-model NAME` and requires a registry-capable backend. The tracking URI is selected before the run begins.
