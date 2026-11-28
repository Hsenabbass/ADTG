"""Combine two aligned score tables using unlabeled calibration from the same fitting window."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.pipeline import sha256
from src.models.base import format_predictions_table, save_predictions_parquet, validate_predictions_table
from src.models.relation_forecast import joint_forecast_score


def apply(neural_path, forecast_path, calibration_path, output_path):
    if output_path.exists():
        raise FileExistsError(f"Choose a new predictions path: {output_path}")
    neural = pd.read_parquet(neural_path)
    forecast = pd.read_parquet(forecast_path)
    validate_predictions_table(neural)
    validate_predictions_table(forecast, expected_event_idx=neural.event_idx)
    with np.load(calibration_path, allow_pickle=False) as c:
        for path in (neural_path, forecast_path):
            request, result = path.parent / "request.json", path.parent / "result.json"
            if request.exists() and result.exists():
                job, done = json.loads(request.read_text()), json.loads(result.read_text())
                if done["status"] != "complete" or sha256(path) != done["artifacts"][path.name]:
                    raise ValueError("A prediction artifact differs from its scored run")
                if job["partitions"]["train"]["membership_sha256"] != c["fit_sha"].item():
                    raise ValueError("The calibration window differs from the training window")
                if path == neural_path and done["checkpoint_sha256"] != c["checkpoint"].item():
                    raise ValueError("Neural calibration used a different checkpoint")
                if path == forecast_path and (job["model"] != "relation_forecast" or job["settings"]["scope"] != "pair"):
                    raise ValueError("Expected the registered dyad relation forecast")
                if path == forecast_path and "forecast_checkpoint" in c and done["checkpoint_sha256"] != c["forecast_checkpoint"].item():
                    raise ValueError("The rate calibration used a different forecast checkpoint")
        result = joint_forecast_score(neural.score,forecast.score,c["neural"],c["change"])
    table = format_predictions_table(neural.event_idx, result)
    save_predictions_parquet(table,output_path,expected_event_idx=neural.event_idx)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("neural",type=Path)
    p.add_argument("forecast",type=Path)
    p.add_argument("calibration",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    apply(args.neural,args.forecast,args.calibration,args.output)
