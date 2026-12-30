"""Network-free regression tests for deterministic experiment behavior."""
import unittest
from unittest.mock import Mock, patch
from contextlib import nullcontext

import pandas as pd
import app


class ExperimentTests(unittest.TestCase):
    def data(self):
        return pd.DataFrame({"acidity": list(range(24)), "quality": [4 + i / 20 for i in range(24)]})

    def test_train_is_repeatable(self):
        _, _, left = app.train(self.data())
        _, _, right = app.train(self.data())
        self.assertEqual(left, right)

    def test_reject_missing_target(self):
        with self.assertRaises(ValueError):
            app.train(pd.DataFrame({"x": [1, 2]}))

    @patch.object(app.mlflow.sklearn, "log_model")
    @patch.object(app.mlflow, "log_param")
    @patch.object(app.mlflow, "log_metric")
    @patch.object(app.mlflow, "start_run", return_value=nullcontext())
    @patch.object(app.mlflow, "get_tracking_uri", return_value="file:///tmp/local-runs")
    @patch.object(app.mlflow, "set_tracking_uri")
    @patch.object(app.pd, "read_csv")
    def test_local_run_does_not_override_remote_tracking(self, read_csv, set_uri, get_uri, start,
                                                         log_metric, log_param, log_model):
        read_csv.return_value = self.data()
        result = app.main(["--data", "synthetic.csv"])
        set_uri.assert_not_called()
        self.assertEqual(set(result), {"rmse", "mae", "r2"})
        self.assertNotIn("registered_model_name", log_model.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
