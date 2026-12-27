from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from app.config import AgentSettings
from app.db.repositories import (
    AuditEventRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from app.domain.action_scoring import (
    MerchantScoringProfile,
    RecoverySourceContext,
    SelectionOutcome,
)
from app.domain.actions import RecoveryAction
from app.domain.customer import Customer
from app.domain.enums import (
    ActionStatus,
    AuditEventType,
    CaseType,
    CommunicationChannel,
    RecoveryActionType,
)
from app.domain.policies import MerchantPolicy
from app.domain.recovery_case import RecoveryCase
from app.policy import PolicyContext
from app.services.action_selector import DEFAULT_RECOVERY_ECONOMICS
from app.services.diagnosis import diagnose_case
from app.services.planner import RecoveryPlanner
from demo.world import CONTACTS, DemoWorld
from simulator import TYPICAL


NOW = datetime(2026, 8, 23, 6, tzinfo=timezone.utc)  # 11:30 in India, outside quiet hours
REMINDER = RecoveryActionType.SEND_REMINDER
PROMISE = RecoveryActionType.REQUEST_PROMISE_TO_PAY
LINK = RecoveryActionType.CREATE_PAYMENT_LINK
PERSON = RecoveryActionType.ESCALATE_TO_HUMAN


class FixedChances:
    """Each action always has the same chance, however long we wait."""

    def __init__(self, chances: dict[RecoveryActionType, float]) -> None:
        self.chances = {action.value: chance for action, chance in chances.items()}

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return rows["action_type"].map(self.chances).to_numpy(dtype=float)


def make_plan(model, *, actions, amount="10000", window_days=30, policy=None, history=(), **case):
    recovery_case = RecoveryCase(
        id="case_1",
        merchant_id="shop",
        customer_id="cust",
        case_type=CaseType.OVERDUE_INVOICE,
        amount_at_risk=Decimal(amount),
        created_at=NOW,
        **case,
    )
    return RecoveryPlanner(model).plan(
        case=recovery_case,
        customer=Customer(id="cust", merchant_id="shop", created_at=NOW - timedelta(days=90)),
        diagnosis=diagnose_case(recovery_case),
        candidates=[
            RecoveryAction(
                case_id="case_1",
                action_type=action,
                channel=(
                    CommunicationChannel.SMS if action in CONTACTS else CommunicationChannel.NONE
                ),
                created_at=NOW,
            )
            for action in actions
        ],
        merchant=MerchantScoringProfile(
            merchant_id="shop", archetype="b2b", average_order_value=Decimal("5000")
        ),
        policy=policy
        or MerchantPolicy(
            merchant_id="shop",
            max_recovery_window_days=window_days,
            human_approval_threshold=Decimal("1000000"),
        ),
        context=PolicyContext(now=NOW, action_history=list(history)),
        source=RecoverySourceContext(),
    )


def test_a_person_waits_until_cheaper_steps_have_failed() -> None:
    model = FixedChances({PERSON: 0.52, PROMISE: 0.48, REMINDER: 0.42})
    result = make_plan(model, actions=[PERSON, PROMISE, REMINDER])

    assert [step.action for step in result.plan][-1] == PERSON
    assert len(result.plan) == 3
    assert result.selected_action.action_type != PERSON


def test_a_person_goes_first_when_nothing_else_works() -> None:
    result = make_plan(FixedChances({PERSON: 0.5, REMINDER: 0.0001}), actions=[REMINDER, PERSON])
    assert result.selected_action.action_type == PERSON


@pytest.mark.parametrize("seed", range(8))
def test_no_other_order_is_worth_more(seed: int) -> None:
    actions = [REMINDER, PROMISE, LINK, PERSON]
    chances = dict(zip(actions, np.random.default_rng(seed).uniform(0.05, 0.7, 4), strict=True))
    amount = 10_000

    def worth(order) -> float:
        total, still_unpaid = 0.0, 1.0
        for action in order:
            rule = DEFAULT_RECOVERY_ECONOMICS.action_rules[action]
            cost = float(rule.direct_cost) + amount * float(rule.friction_rate)
            total += still_unpaid * (chances[action] * amount - cost)
            still_unpaid *= 1 - chances[action]
            if action == PERSON:
                break
        return total

    best = max(worth(order) for size in (1, 2, 3) for order in permutations(actions, size))
    result = make_plan(FixedChances(chances), actions=actions, amount=str(amount))
    # The planner also charges a little for each hour of delay.
    assert float(result.selected_score.expected_recovery_value) == pytest.approx(best, rel=0.01)


def test_a_longer_wait_is_chosen_when_customers_pay_slowly() -> None:
    class SlowPayers:
        def predict(self, rows: pd.DataFrame) -> np.ndarray:
            return np.where(rows["follow_up_hours"] >= 96, 0.5, 0.05)

    result = make_plan(SlowPayers(), actions=[REMINDER, PROMISE, PERSON])
    assert result.plan[0].follow_up_hours >= 96
    assert result.selected_action.metadata["follow_up_hours"] >= 96


def test_no_step_starts_after_the_window_but_the_last_link_stays_open() -> None:
    model = FixedChances({REMINDER: 0.3, PROMISE: 0.3, LINK: 0.3})
    result = make_plan(model, actions=[REMINDER, PROMISE, LINK], window_days=4)
    deadline = NOW + timedelta(days=4)

    assert len(result.plan) > 1
    assert all(step.run_at < deadline for step in result.plan)
    last = result.plan[-1]
    assert last.follow_up_hours == 96
    assert last.run_at + timedelta(hours=last.follow_up_hours) > deadline


def test_future_steps_obey_the_contact_limit() -> None:
    policy = MerchantPolicy(
        merchant_id="shop",
        max_contacts_per_case=1,
        contact_window_days=30,
        max_recovery_window_days=30,
    )
    model = FixedChances({REMINDER: 0.3, PROMISE: 0.3, LINK: 0.3})
    result = make_plan(model, actions=[REMINDER, PROMISE, LINK], policy=policy)
    assert len(result.plan) == 1


def test_large_amounts_still_need_approval() -> None:
    policy = MerchantPolicy(
        merchant_id="shop", human_approval_threshold=Decimal("5000"), max_recovery_window_days=30
    )
    result = make_plan(FixedChances({REMINDER: 0.4}), actions=[REMINDER], policy=policy)
    assert result.outcome == SelectionOutcome.REQUIRE_APPROVAL
    assert result.selected_action.status == ActionStatus.REQUIRES_APPROVAL


def test_nothing_is_planned_when_policy_blocks_everything() -> None:
    policy = MerchantPolicy(merchant_id="shop", max_contacts_per_case=0)
    result = make_plan(FixedChances({REMINDER: 0.4}), actions=[REMINDER], policy=policy)
    assert result.outcome == SelectionOutcome.NO_ELIGIBLE_ACTION
    assert result.excluded_actions[0].policy_reason == "contact_limit_reached"


def test_the_agent_follows_its_plan(tmp_path) -> None:
    settings = AgentSettings(decisions="plan")
    world = DemoWorld(
        cases=25,
        seed=81,
        database_url=f"sqlite+pysqlite:///{tmp_path}/demo.db",
        behaviour=TYPICAL,
        settings=settings,
    )
    world.advance(24 * 9, auto_approve=True)

    with world.factory() as session:
        gaps_checked = 0
        for case in RecoveryCaseRepository(session).list_recent(limit=None):
            events = AuditEventRepository(session).list_for_case(case.id)
            assert not [e for e in events if e.event_type == AuditEventType.ERROR]
            decided = [e for e in events if e.event_type == AuditEventType.ACTION_SCORED]
            assert all(e.data["plan"] for e in decided)

            done = sorted(
                (
                    action
                    for action in RecoveryActionRepository(session).list_for_case(case.id)
                    if action.status == ActionStatus.EXECUTED
                ),
                key=lambda action: action.executed_at,
            )
            assert len(done) <= settings.max_steps_per_case + 1  # Waiting is not a step.
            for action, following in zip(done, done[1:], strict=False):
                wait = timedelta(hours=action.metadata["follow_up_hours"])
                assert following.executed_at >= action.executed_at + wait
                gaps_checked += 1
        assert gaps_checked > 0
    world.engine.dispose()


def test_a_misspelled_setting_is_refused(monkeypatch) -> None:
    monkeypatch.setenv("RECOVERAI_DECISIONS", "plam")
    with pytest.raises(ValueError, match="plam"):
        AgentSettings.from_env()
