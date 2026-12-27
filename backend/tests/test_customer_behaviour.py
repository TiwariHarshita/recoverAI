from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.domain.actions import RecoveryAction
from app.domain.enums import ActionStatus, CommunicationChannel, RecoveryActionType
from app.db.repositories import (
    CustomerRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from demo.world import CONTACTS, DemoWorld
from simulator import (
    HARSH,
    STEADY,
    TYPICAL,
    CustomerBehaviour,
    RecoveryEnvironment,
    generate_recovery_cases,
    generate_synthetic_population,
)


NOW = datetime(2026, 8, 23, 12, tzinfo=timezone.utc)
REMINDER = RecoveryActionType.SEND_REMINDER
PERSON = RecoveryActionType.ESCALATE_TO_HUMAN
WAIT = RecoveryActionType.WAIT


def days_ago(*days: float) -> list[datetime]:
    return [NOW - timedelta(days=item) for item in days]


@pytest.mark.parametrize("behaviour", [TYPICAL, HARSH])
def test_each_contact_wears_the_customer_down(behaviour: CustomerBehaviour) -> None:
    left = [
        behaviour.willingness("cust", REMINDER, days_ago(*range(count)), NOW)
        for count in range(4)
    ]
    assert left[0] == 1
    assert left == sorted(left, reverse=True) and len(set(left)) == 4


def test_a_break_helps_and_a_person_is_less_tiring() -> None:
    yesterday, last_week = days_ago(1), days_ago(7)
    after_message = TYPICAL.willingness("cust", REMINDER, yesterday, NOW)

    assert TYPICAL.willingness("cust", REMINDER, last_week, NOW) > after_message
    assert TYPICAL.willingness("cust", PERSON, yesterday, NOW) > after_message
    assert TYPICAL.willingness("cust", WAIT, yesterday, NOW) == 1


def test_only_some_customers_are_slow_or_easily_tired() -> None:
    people = [f"cust_{number}" for number in range(2000)]
    tired = sum(TYPICAL.is_easily_tired(person) for person in people) / len(people)
    slow = sum(TYPICAL.delay_multiplier(person) > 1 for person in people) / len(people)

    assert tired == pytest.approx(TYPICAL.easily_tired_share, abs=0.04)
    assert slow == pytest.approx(TYPICAL.slow_payer_share, abs=0.04)


def test_more_contacts_make_opting_out_more_likely() -> None:
    assert STEADY.opt_out_chance(days_ago(0, 1, 2), NOW) == 0
    once = TYPICAL.opt_out_chance(days_ago(0), NOW)
    assert 0 < once < TYPICAL.opt_out_chance(days_ago(0, 1), NOW)
    assert once < HARSH.opt_out_chance(days_ago(0), NOW)


def test_steady_customers_ignore_history_and_others_do_not() -> None:
    population = generate_synthetic_population(
        merchant_count=2, customers_per_merchant=20, seed=11, reference_time=NOW
    )
    scenario = next(
        item
        for item in generate_recovery_cases(population, 20, seed=12, reference_time=NOW).scenarios
        if item.case.customer_id
    )
    merchant = next(m for m in population.merchants if m.id == scenario.case.merchant_id)
    customer = next(c for c in population.customers if c.id == scenario.case.customer_id)
    action = RecoveryAction(
        case_id=scenario.case.id, action_type=REMINDER, channel=CommunicationChannel.SMS
    )

    def chance(behaviour: CustomerBehaviour, contacts: list[datetime]) -> float:
        return RecoveryEnvironment(seed=13, behaviour=behaviour).recovery_probability(
            scenario, merchant, customer, action, now=NOW, contacts=contacts
        )

    assert chance(STEADY, days_ago(1, 2)) == chance(STEADY, []) == chance(TYPICAL, [])
    assert chance(HARSH, days_ago(1, 2)) < chance(TYPICAL, days_ago(1, 2)) < chance(TYPICAL, [])


def test_the_agent_leaves_customers_alone_once_they_opt_out(tmp_path) -> None:
    always = CustomerBehaviour(name="always opts out", opt_out_per_contact=1)
    world = DemoWorld(
        cases=15, seed=71, database_url=f"sqlite+pysqlite:///{tmp_path}/demo.db", behaviour=always
    )
    world.advance(24 * 10, auto_approve=True)

    assert world.opted_out
    with world.factory() as session:
        for case in RecoveryCaseRepository(session).list_recent(limit=None):
            if case.customer_id not in world.opted_out:
                continue
            assert CustomerRepository(session).get(case.customer_id).do_not_contact
            contacts = [
                action
                for action in RecoveryActionRepository(session).list_for_case(case.id)
                if action.action_type in CONTACTS and action.status == ActionStatus.EXECUTED
            ]
            assert len(contacts) <= 1
    world.engine.dispose()
