"""Chance that one recovery step gets paid before the agent follows up.

Unlike the first models, this one knows the case so far: how many steps were
tried, how recently the customer was contacted, and how long we will wait.
That is what makes it possible to plan several steps ahead.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.dataset import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    prepare_model_features,
)


# These describe how one decision was made, not the case or the customer, and
# can't be known for a step that is only being planned.
NOT_KNOWN_AHEAD = {
    "policy_decision_at_selection",
    "eligible_action_count",
    "action_delay_hours",
    "was_deferred",
}
HISTORY_CATEGORIES = ("failure_and_action",)
HISTORY_NUMBERS = ("steps_tried", "hours_since_last_contact", "follow_up_hours")

CATEGORIES = [*(c for c in CATEGORICAL_FEATURES if c not in NOT_KNOWN_AHEAD), *HISTORY_CATEGORIES]
NUMBERS = [
    *(c for c in (*NUMERIC_FEATURES, *BOOLEAN_FEATURES) if c not in NOT_KNOWN_AHEAD),
    *HISTORY_NUMBERS,
]
NEVER_CONTACTED_HOURS = 24 * 30.0
FORMAT_VERSION = 1

ModelKind = Literal["catboost", "logistic"]


def describe_history(
    *,
    failure_class: str,
    action_type: str,
    contacts: Sequence[datetime],
    steps_tried: int,
    execute_at: datetime,
    follow_up_hours: float,
) -> dict[str, Any]:
    """The extra facts this model needs. Training and planning both use this."""
    since = (
        (execute_at - max(contacts)).total_seconds() / 3600 if contacts else NEVER_CONTACTED_HOURS
    )
    return {
        "failure_and_action": f"{failure_class}|{action_type}",
        "steps_tried": steps_tried,
        "hours_since_last_contact": min(since, NEVER_CONTACTED_HOURS),
        "follow_up_hours": follow_up_hours,
    }


class StepChanceModel:
    def __init__(self, kind: ModelKind = "catboost", *, seed: int = 42) -> None:
        self.kind = kind
        if kind == "catboost":
            self.estimator: Any = CatBoostClassifier(
                iterations=600,
                depth=4,
                learning_rate=0.05,
                l2_leaf_reg=10,
                cat_features=CATEGORIES,
                random_seed=seed,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
            )
        else:
            self.estimator = make_pipeline(
                ColumnTransformer(
                    [
                        (
                            "numbers",
                            make_pipeline(
                                SimpleImputer(strategy="median", add_indicator=True),
                                StandardScaler(),
                            ),
                            NUMBERS,
                        ),
                        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORIES),
                    ]
                ),
                LogisticRegression(max_iter=3000, C=0.3),
            )

    def fit(self, histories: pd.DataFrame) -> StepChanceModel:
        self.estimator.fit(self._features(histories), histories[TARGET_COLUMN].astype(int))
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict_proba(self._features(rows))[:, 1], dtype=float)

    @staticmethod
    def _features(rows: pd.DataFrame) -> pd.DataFrame:
        base = prepare_model_features(rows)
        frame = pd.concat([base, rows[[*HISTORY_CATEGORIES, *HISTORY_NUMBERS]]], axis=1)
        frame = frame[[*NUMBERS, *CATEGORIES]].copy()
        frame[NUMBERS] = frame[NUMBERS].astype(float)
        frame[CATEGORIES] = frame[CATEGORIES].astype(object).fillna("missing").astype(str)
        return frame

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "version": FORMAT_VERSION,
                "kind": self.kind,
                "features": [*NUMBERS, *CATEGORIES],
                "estimator": self.estimator,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> StepChanceModel:
        saved = joblib.load(path)
        if saved["version"] != FORMAT_VERSION or saved["features"] != [*NUMBERS, *CATEGORIES]:
            raise ValueError("This model was trained for different features. Train it again.")
        model = cls(saved["kind"])
        model.estimator = saved["estimator"]
        return model
