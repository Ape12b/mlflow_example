# MLflow wine-quality experiment

A compact regression experiment that fits ElasticNet to physicochemical wine-quality features, evaluates a held-out split, and records hyperparameters, RMSE, MAE, R², and a model artifact in MLflow. The dataset attribution is preserved in [app.py](app.py).

## Run

Install the dependencies in an isolated Python environment and run:

```bash
python -m pip install -r requirements.txt
python app.py 0.5 0.5
```

The arguments are the ElasticNet alpha and L1 ratio. The script downloads the dataset from the MLflow example repository, so the first run needs network access. Results depend on the dataset version and environment; no verified score is asserted here.

## Tracking caution

The current script changes the tracking URI inside an active run and points model logging at a DagsHub server. Treat it as a historical remote-tracking experiment, not a guaranteed offline runnable package. Before executing against a remote service, configure authorized credentials using environment variables or a credential manager (never paste a token into this README or the repository). A complete local-only run requires removing that in-run remote URI override or making it configurable before starting the run.

The next practical improvement is selecting the tracking backend before `start_run()`, failing fast if the dataset download fails, and recording the data/version alongside the fitted model. This will make local and remote runs comparable.
