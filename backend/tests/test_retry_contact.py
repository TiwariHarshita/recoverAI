"""A retry is a new payment link, so it must reach the customer and obey contact rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import numpy as np
import pytest

from app.config import AgentSettings
from app.db.database import build_engine, build_session_factory, create_schema
from app.db.repositories import (
    CustomerRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from app.domain.actions import RecoveryAction
from app.domain.customer import Customer
from app.domain.enums import (
    ActionStatus,
    CaseType,
    CommunicationChannel,
    FailureClass,
    PolicyDecision,
    RecoveryActionType,
    RecoveryCaseStatus,
)
from app.domain.policies import MerchantPolicy
from app.domain.recovery_case import RecoveryCase
from app.integrations.razorpay import RazorpayAPIError, RazorpayTransportError
from app.policy import MerchantPolicyEngine
from app.policy.models import PolicyContext, PolicyReason
from app.services.action_executor import PAYMENT_LINK_ACTIONS
from app.services.candidate_actions import generate_candidate_actions
from app.services.diagnosis import diagnose_case
from app.services.recovery_service import RecoveryService


# The default quiet hours are 21:00 to 08:00 in India.
DAY = datetime(2026, 8, 24, 6, 30, tzinfo=timezone.utc)  # 12:00 in India
NIGHT = datetime(2026, 8, 24, 17, 30, tzinfo=timezone.utc)  # 23:00 in India
RETRIES = [RecoveryActionType.IMMEDIATE_RETRY, RecoveryActionType.DELAYED_RETRY]


def make_case(
    now: datetime, amount: str = "5000", reason: str = "insufficient_funds"
) -> RecoveryCase:
    return RecoveryCase(
        id="rc_retry",
        merchant_id="merchant_test",
        customer_id="cust_test",
        case_type=CaseType.PAYMENT_FAILURE,
        amount_at_risk=Decimal(amount),
        error_reason=reason,
        payment_id="pay_original",
        created_at=now,
        updated_at=now,
    )


def sms(action_type: RecoveryActionType, **values) -> RecoveryAction:
    return RecoveryAction(
        case_id="rc_retry", action_type=action_type, channel=CommunicationChannel.SMS, **values
    )


def check(action: RecoveryAction, now: datetime, **context):
    return MerchantPolicyEngine().evaluate(
        make_case(now),
        action,
        MerchantPolicy(merchant_id="merchant_test"),
        PolicyContext(now=now, **context),
    )


# -- rules -------------------------------------------------------------------


@pytest.mark.parametrize("failure_class", list(FailureClass))
def test_every_suggested_link_has_a_way_to_reach_the_customer(failure_class) -> None:
    case = make_case(DAY)
    diagnosis = diagnose_case(case).model_copy(update={"failure_class": failure_class})

    for action in generate_candidate_actions(case, diagnosis).actions:
        if action.action_type in PAYMENT_LINK_ACTIONS | {RecoveryActionType.DELAYED_RETRY}:
            assert action.channel != CommunicationChannel.NONE, action.action_type


@pytest.mark.parametrize("action_type", RETRIES)
def test_retry_respects_do_not_contact(action_type) -> None:
    result = check(sms(action_type), DAY, customer_do_not_contact=True)

    assert result.decision == PolicyDecision.BLOCKED
    assert result.reason == PolicyReason.CUSTOMER_DO_NOT_CONTACT


@pytest.mark.parametrize("action_type", RETRIES)
def test_retry_waits_for_quiet_hours_to_end(action_type) -> None:
    result = check(sms(action_type), NIGHT)

    assert result.decision == PolicyDecision.DEFERRED
    assert result.reason == PolicyReason.QUIET_HOURS


@pytest.mark.parametrize("action_type", RETRIES)
def test_sent_retries_use_up_the_contact_limit(action_type) -> None:
    sent = [
        sms(
            action_type,
            status=ActionStatus.EXECUTED,
            created_at=DAY - timedelta(days=days),
            executed_at=DAY - timedelta(days=days),
        )
        for days in (1, 2, 3)
    ]

    result = check(sms(RecoveryActionType.SEND_REMINDER), DAY, action_history=sent)

    assert result.decision == PolicyDecision.BLOCKED
    assert result.reason == PolicyReason.CONTACT_LIMIT_REACHED


# -- the whole agent -----------------------------------------------------------


class OnlyDelayedRetryWorks:
    def predict(self, frame):
        return np.where(frame["action_type"] == "delayed_retry", 0.9, 0.0)

    predict_recovery_probability = predict  # The one-step method's name for it.


class FakeRazorpay:
    def __init__(self) -> None:
        self.requests = []
        self.cancelled = []
        self.links = {}
        self.lose_replies = 0  # The link is created, but the reply never arrives.
        self.can_search = True
        self.payment = {"status": "failed"}  # Set to an error to raise it.

    def fetch_payment(self, payment_id):
        if isinstance(self.payment, Exception):
            raise self.payment
        return {"id": payment_id, "amount": 500000, **self.payment}

    def cancel_payment_link(self, payment_link_id):
        self.cancelled.append(payment_link_id)
        for link in self.links.values():
            if link["id"] == payment_link_id:
                link["status"] = "cancelled"
        return {"id": payment_link_id, "status": "cancelled"}

    def create_payment_link(self, request):
        self.requests.append(request)
        if request.reference_id in self.links:
            raise RazorpayAPIError(
                "payment link creation with reference ID already attempted", status_code=400
            )
        link = {
            "id": f"plink_{len(self.links) + 1}",
            "short_url": "https://rzp.io/i/1",
            "status": "created",
        }
        self.links[request.reference_id] = link
        if self.lose_replies:
            self.lose_replies -= 1
            raise RazorpayTransportError("Razorpay API request timed out")
        return dict(link)

    def find_payment_link(self, reference_id):
        if not self.can_search:
            raise RazorpayTransportError("Razorpay API request timed out")
        return self.links.get(reference_id)


class Agent:
    def __init__(
        self,
        session,
        now: datetime,
        *,
        decisions: str,
        amount: str,
        do_not_contact: bool,
        reason: str,
    ) -> None:
        self.session, self.now, self.razorpay = session, now, FakeRazorpay()
        CustomerRepository(session).save(
            Customer(
                id="cust_test",
                merchant_id="merchant_test",
                phone="+919999999999",
                created_at=now - timedelta(days=100),
                historical_payment_success_rate=0.9,
                do_not_contact=do_not_contact,
            )
        )
        RecoveryCaseRepository(session).save(make_case(now, amount, reason))
        session.commit()
        self.service = RecoveryService(
            session,
            settings=AgentSettings(notify_customers=True, decisions=decisions),
            razorpay_client=self.razorpay,
            probability_model=OnlyDelayedRetryWorks(),
            clock=lambda: self.now,
        )

    @property
    def case(self) -> RecoveryCase:
        return RecoveryCaseRepository(self.session).get("rc_retry")

    @property
    def action(self) -> RecoveryAction:
        return RecoveryActionRepository(self.session).get(self.case.selected_action_id)


@pytest.fixture(params=["plan", "one_step"])
def start_agent(request):
    engine = build_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)
    session = build_session_factory(engine)()

    def start(
        now, *, amount="5000", do_not_contact=False, reason="insufficient_funds"
    ) -> Agent:
        agent = Agent(
            session,
            now,
            decisions=request.param,
            amount=amount,
            do_not_contact=do_not_contact,
            reason=reason,
        )
        agent.service.start("rc_retry")
        return agent

    yield start
    session.close()
    engine.dispose()


def test_delayed_retry_is_texted_to_the_customer_after_its_wait(start_agent) -> None:
    agent = start_agent(DAY)
    assert agent.action.action_type == RecoveryActionType.DELAYED_RETRY
    assert agent.action.scheduled_for == DAY + timedelta(hours=24)

    agent.now = DAY + timedelta(hours=24)
    assert agent.service.step("rc_retry")

    assert len(agent.razorpay.requests) == 1
    assert agent.razorpay.requests[0].notify_sms is True
    assert agent.razorpay.requests[0].customer.contact == "+919999999999"
    assert agent.action.metadata["customer_notified"] is True
    assert agent.case.previous_contacts == 1


def test_delayed_retry_planned_at_night_keeps_its_wait_and_then_avoids_the_night(
    start_agent,
) -> None:
    agent = start_agent(NIGHT)
    # Not 08:00 the next morning, which would be only nine hours later.
    assert agent.action.scheduled_for >= NIGHT + timedelta(hours=24)

    agent.now = NIGHT + timedelta(hours=24)
    agent.service.step("rc_retry")
    morning = NIGHT + timedelta(hours=33)  # 08:00 in India
    assert agent.razorpay.requests == []
    assert agent.action.scheduled_for == morning

    agent.now = morning
    agent.service.step("rc_retry")
    assert len(agent.razorpay.requests) == 1


def test_approving_a_delayed_retry_at_night_keeps_its_wait(start_agent) -> None:
    agent = start_agent(NIGHT, amount="30000")
    assert agent.case.status == RecoveryCaseStatus.WAITING_APPROVAL

    agent.service.approve("rc_retry", approver="Asha")

    assert agent.case.status == RecoveryCaseStatus.ACTION_SCHEDULED
    assert agent.action.scheduled_for >= NIGHT + timedelta(hours=24)
    assert agent.razorpay.requests == []


def test_do_not_contact_customer_is_never_sent_a_retry(start_agent) -> None:
    agent = start_agent(DAY, do_not_contact=True)

    for _ in range(8):
        agent.now += timedelta(days=1)
        agent.service.step("rc_retry")

    assert agent.razorpay.requests == []
    assert agent.case.status == RecoveryCaseStatus.ESCALATED


@pytest.mark.parametrize("amount", ["500", "5000", "90000"])
def test_possible_fraud_goes_to_a_person_without_contacting_the_customer(
    start_agent, amount
) -> None:
    agent = start_agent(DAY, amount=amount, reason="payment_risk_check_failed")

    assert agent.case.status == RecoveryCaseStatus.ESCALATED
    assert agent.razorpay.requests == []


def test_fraud_warning_on_our_own_link_stops_further_contact(start_agent) -> None:
    agent = start_agent(DAY)
    agent.now += timedelta(hours=24)
    agent.service.step("rc_retry")
    assert len(agent.razorpay.requests) == 1

    case = agent.case
    case.metadata = {**case.metadata, "risk_flagged": True}
    RecoveryCaseRepository(agent.session).save(case)

    # The next follow-up is days away, but this cannot wait.
    assert agent.service.step("rc_retry")
    assert agent.case.status == RecoveryCaseStatus.ESCALATED
    assert agent.razorpay.cancelled == ["plink_1"]
    assert len(agent.razorpay.requests) == 1


def agent_about_to_send(start_agent, payment) -> Agent:
    agent = start_agent(DAY)
    agent.razorpay.payment = payment
    agent.now += timedelta(hours=24)
    agent.service.step("rc_retry")
    return agent


@pytest.mark.parametrize(
    ("payment", "status"),
    [
        ({"status": "captured"}, RecoveryCaseStatus.RECOVERED),
        ({"status": "authorized"}, RecoveryCaseStatus.ESCALATED),
        ({"status": "refunded"}, RecoveryCaseStatus.ESCALATED),
        ({"status": "captured", "amount_refunded": 100}, RecoveryCaseStatus.ESCALATED),
        ({"status": "captured", "amount": 100}, RecoveryCaseStatus.ESCALATED),
        ({"status": "something_new"}, RecoveryCaseStatus.ESCALATED),
    ],
)
def test_customer_is_not_asked_again_when_the_original_payment_changed(
    start_agent, payment, status
) -> None:
    agent = agent_about_to_send(start_agent, payment)

    assert agent.razorpay.requests == []
    assert agent.case.status == status
    paid = Decimal("5000") if status == RecoveryCaseStatus.RECOVERED else Decimal("0")
    assert agent.case.recovered_amount == paid


def test_agent_waits_while_the_original_payment_is_processing(start_agent) -> None:
    agent = agent_about_to_send(start_agent, {"status": "created"})
    assert agent.razorpay.requests == []
    assert agent.case.status == RecoveryCaseStatus.ACTION_SCHEDULED

    agent.razorpay.payment = {"status": "failed"}
    agent.now += timedelta(hours=1)
    agent.service.step("rc_retry")
    assert len(agent.razorpay.requests) == 1


def test_nothing_is_sent_when_razorpay_cannot_confirm_the_payment(start_agent) -> None:
    agent = agent_about_to_send(start_agent, RazorpayTransportError("timed out"))
    for _ in range(3):
        agent.now += timedelta(hours=1)
        agent.service.step("rc_retry")

    assert agent.razorpay.requests == []
    assert agent.case.status == RecoveryCaseStatus.ESCALATED


@pytest.mark.parametrize("can_search_at_once", [True, False])
def test_a_link_is_kept_when_only_the_reply_was_lost(start_agent, can_search_at_once) -> None:
    agent = start_agent(DAY)
    agent.razorpay.lose_replies = 1
    agent.razorpay.can_search = can_search_at_once
    agent.now += timedelta(hours=24)
    agent.service.step("rc_retry")
    if not can_search_at_once:
        assert agent.case.status == RecoveryCaseStatus.ACTION_SCHEDULED
        agent.razorpay.can_search = True
        agent.now += timedelta(hours=1)
        agent.service.step("rc_retry")

    assert agent.case.status == RecoveryCaseStatus.ACTION_EXECUTED
    assert agent.action.metadata["razorpay_payment_link_id"] == "plink_1"
    assert "link_unclear" not in agent.action.metadata
    assert agent.razorpay.cancelled == []
    assert agent.case.previous_contacts == 1


def test_an_unseen_link_is_cancelled_when_the_case_is_stopped(start_agent) -> None:
    agent = start_agent(DAY)
    agent.razorpay.lose_replies, agent.razorpay.can_search = 1, False
    agent.now += timedelta(hours=24)
    agent.service.step("rc_retry")

    agent.razorpay.can_search = True
    agent.service.stop("rc_retry", actor="Asha")

    assert agent.case.status == RecoveryCaseStatus.STOPPED
    assert agent.razorpay.cancelled == ["plink_1"]


def test_paying_twice_is_checked_by_a_person(start_agent) -> None:
    agent = start_agent(DAY)
    case = agent.case
    case.recovered_amount = Decimal("1000")
    RecoveryCaseRepository(agent.session).save(case)
    agent.razorpay.payment = {"status": "captured"}
    agent.now += timedelta(hours=24)
    agent.service.step("rc_retry")

    assert agent.razorpay.requests == []
    assert agent.case.status == RecoveryCaseStatus.ESCALATED


@pytest.mark.parametrize(
    ("amount", "days_later", "status"),
    [
        ("5000", 0, RecoveryCaseStatus.ACTION_SCHEDULED),
        ("30000", 0, RecoveryCaseStatus.WAITING_APPROVAL),
        ("5000", 60, RecoveryCaseStatus.ACTION_SCHEDULED),  # The recovery window is over.
    ],
)
def test_fraud_warning_comes_before_any_other_reason(
    start_agent, amount, days_later, status
) -> None:
    agent = start_agent(DAY, amount=amount)
    case = agent.case
    assert case.status == status
    case.metadata = {**case.metadata, "risk_flagged": True}
    RecoveryCaseRepository(agent.session).save(case)

    agent.now += timedelta(days=days_later)
    assert agent.service.step("rc_retry")

    assert agent.case.status == RecoveryCaseStatus.ESCALATED
    assert "risk check" in agent.action.reason
    assert agent.razorpay.requests == []
