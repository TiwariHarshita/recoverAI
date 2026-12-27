"""Train both step models on complete case histories and keep the better one.

    python -m experiments.train_step_chance

They learn from "typical" customers only, then are tested on new merchants and
customers of all three kinds. Real customers won't match our assumptions either,
so a model that only works on the kind it was trained on isn't good enough.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from app.config import BACKEND_DIR, MODEL_PATH
from app.ml.catboost_model import CatBoostRecoveryModel
from app.ml.step_chance import StepChanceModel
from simulator import BEHAVIOURS, TYPICAL
from simulator.case_histories import generate_case_histories


OUTPUT = BACKEND_DIR / "artifacts" / "models"


def calibration_error(actual: np.ndarray, predicted: np.ndarray, groups: int = 10) -> float:
    """Average gap between the predicted chance and how often it really happened."""
    order = np.array_split(np.argsort(predicted), groups)
    gaps = [abs(actual[part].mean() - predicted[part].mean()) * len(part) for part in order]
    return float(sum(gaps) / len(actual))


def score(rows: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    actual = rows["recovered"].to_numpy()
    true_chance = rows["latent_recovery_probability"].to_numpy()
    later = (rows["step"] > 1).to_numpy()
    values = {
        "roc_auc": roc_auc_score(actual, predicted),
        "log_loss": log_loss(actual, predicted),
        "brier": brier_score_loss(actual, predicted),
        "calibration_error": calibration_error(actual, predicted),
        "gap_to_true_chance": np.abs(predicted - true_chance).mean(),
        "gap_to_true_chance_after_step_1": np.abs(predicted - true_chance)[later].mean(),
    }
    return {name: round(float(value), 4) for name, value in values.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cases", type=int, default=20_000)
    parser.add_argument("--test-cases", type=int, default=6_000)
    parser.add_argument("--seed", type=int, default=6000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    train = generate_case_histories(cases=args.train_cases, behaviour=TYPICAL, seed=args.seed)
    tests = {
        name: generate_case_histories(
            cases=args.test_cases, behaviour=behaviour, seed=args.seed + 1000
        )
        for name, behaviour in BEHAVIOURS.items()
    }
    today = CatBoostRecoveryModel.load(MODEL_PATH)
    models = {kind: StepChanceModel(kind).fit(train) for kind in ("catboost", "logistic")}
    predictors = {
        "today": today.predict_recovery_probability,
        **{kind: model.predict for kind, model in models.items()},
    }

    report = {
        "simulated": True,
        "trained_on": {"customers": TYPICAL.name, "cases": args.train_cases, "steps": len(train)},
        "tested_on": {name: {"steps": len(rows)} for name, rows in tests.items()},
        "results": {
            name: {who: score(rows, predict(rows)) for who, predict in predictors.items()}
            for name, rows in tests.items()
        },
    }
    # Judge by the average error over all three kinds of customer.
    average = {
        kind: np.mean([results[kind]["log_loss"] for results in report["results"].values()])
        for kind in models
    }
    report["chosen"] = min(average, key=average.get)
    models[report["chosen"]].save(args.output / "step_chance.joblib")
    path = args.output / "step_chance.metrics.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    for name, results in report["results"].items():
        print(f"\n{name} customers")
        print(pd.DataFrame(results).T.to_string())
    print(f"\nChosen: {report['chosen']}. Saved to {path}")


if __name__ == "__main__":
    main()
