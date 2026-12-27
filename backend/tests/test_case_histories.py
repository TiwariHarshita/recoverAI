from __future__ import annotations

import pandas as pd
import pytest

from app.ml.dataset import HIDDEN_SIMULATOR_COLUMNS, IDENTIFIER_COLUMNS, POST_OUTCOME_COLUMNS
from app.ml.step_chance import CATEGORIES, NUMBERS, StepChanceModel
from simulator import STEADY, TYPICAL, CustomerBehaviour
from simulator.case_histories import CONTACTS, generate_case_histories


SMALL = {"merchants": 6, "customers_per_merchant": 60}
CONTACT_NAMES = {action.value for action in CONTACTS}


@pytest.fixture(scope="module")
def histories() -> pd.DataFrame:
    return generate_case_histories(cases=2500, behaviour=TYPICAL, seed=51, **SMALL)


@pytest.fixture(scope="module")
def model(histories: pd.DataFrame) -> StepChanceModel:
    return StepChanceModel("catboost").fit(histories)


def test_the_same_seed_gives_the_same_histories() -> None:
    first, second = (
        generate_case_histories(cases=80, behaviour=TYPICAL, seed=9, **SMALL) for _ in range(2)
    )
    pd.testing.assert_frame_equal(first, second)


def test_each_history_is_a_real_sequence(histories: pd.DataFrame) -> None:
    assert (histories["step"] > 1).sum() > 500
    for _, case in histories.groupby("case_id"):
        assert list(case["step"]) == list(range(1, len(case) + 1))
        assert case["action_type"].is_unique
        # Nothing happens after a payment or after a person takes over.
        assert not case["recovered"].iloc[:-1].any()
        assert "escalate_to_human" not in set(case["action_type"].iloc[:-1])
        earlier = case["action_type"].isin(CONTACT_NAMES).cumsum().shift(fill_value=0)
        added = case["previous_contacts"] - case["previous_contacts"].iloc[0]
        assert list(added) == list(earlier)


def test_nobody_is_messaged_after_opting_out() -> None:
    always = CustomerBehaviour(name="always opts out", opt_out_per_contact=1)
    rows = generate_case_histories(cases=400, behaviour=always, seed=52, **SMALL)
    messages = rows[rows["action_type"].isin(CONTACT_NAMES)].groupby("case_id").size()

    assert rows["customer_do_not_contact"].any()
    assert messages.max() == 1


def test_results_match_the_simulated_chances(histories: pd.DataFrame) -> None:
    assert histories["recovered"].mean() == pytest.approx(
        histories["latent_recovery_probability"].mean(), abs=0.03
    )


def test_the_model_never_sees_the_answer() -> None:
    secret = {*HIDDEN_SIMULATOR_COLUMNS, *POST_OUTCOME_COLUMNS, *IDENTIFIER_COLUMNS, "recovered"}
    assert not secret & {*NUMBERS, *CATEGORIES}


def test_the_model_learns_that_waiting_longer_brings_in_more(
    histories: pd.DataFrame, model: StepChanceModel
) -> None:
    links = histories[histories["action_type"] == "create_payment_link"]
    day, week = (model.predict(links.assign(follow_up_hours=hours)).mean() for hours in (24, 168))
    assert week > day + 0.1


def test_a_saved_model_gives_the_same_answers(
    histories: pd.DataFrame, model: StepChanceModel, tmp_path
) -> None:
    rows = histories.head(50)
    model.save(tmp_path / "model.joblib")
    loaded = StepChanceModel.load(tmp_path / "model.joblib")
    assert loaded.predict(rows) == pytest.approx(model.predict(rows))


def test_steady_customers_do_not_opt_out() -> None:
    rows = generate_case_histories(cases=300, behaviour=STEADY, seed=53, **SMALL)
    already = rows.groupby("case_id")["customer_do_not_contact"]
    assert (already.first() == already.last()).all()
