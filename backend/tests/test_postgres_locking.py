"""Workers and webhooks take turns on a case. Only a real PostgreSQL can prove it."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Barrier, Timer

import httpx
import numpy as np
import pytest

from app.api.deps import get_db_session
from app.api.webhooks import get_agent_runner
from app.config import AgentSettings
from app.db.database import session_scope
from app.db.repositories import RecoveryCaseRepository
from app.domain.enums import CaseType, RecoveryCaseStatus
from app.domain.recovery_case import RecoveryCase
from app.integrations.razorpay_webhooks import RazorpayWebhookSettings
from app.main import app
from app.services.recovery_service import RecoveryService, run_due_cases
from app.services.webhook_processor import RazorpayWebhookProcessor


pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="Set TEST_DATABASE_URL to a PostgreSQL database.",
)

SECRET = "test-only-secret"
NOON_IN_INDIA = datetime(2026, 8, 24, 6, 30, tzinfo=timezone.utc)


class FakeRazorpay:
    def __init__(self) -> None:
        self.references: list[str] = []

    def create_payment_link(self, request):
        self.references.append(request.reference_id)
        return {
            "id": f"plink_{len(self.references)}",
            "short_url": "https://rzp.io/i/x",
            "status": "created",
        }


class OnlyLinksWork:
    def predict(self, frame):
        return np.where(frame["action_type"] == "create_payment_link", 0.9, 0.0)


def add_cases(factory, count: int) -> None:
    with factory() as session:
        for number in range(count):
            RecoveryCaseRepository(session).save(
                RecoveryCase(
                    id=f"rc_{number}",
                    merchant_id="merchant_1",
                    customer_id=f"cust_{number}",
                    case_type=CaseType.PAYMENT_FAILURE,
                    amount_at_risk=Decimal("5000"),
                    error_reason="card_expired",
                    created_at=NOON_IN_INDIA - timedelta(hours=1),
                    updated_at=NOON_IN_INDIA - timedelta(hours=1),
                )
            )
        session.commit()


def test_a_locked_case_is_skipped_until_it_is_released(db) -> None:
    _, factory = db
    add_cases(factory, 1)

    with factory() as first, factory() as second:
        assert RecoveryCaseRepository(first).lock("rc_0") is not None
        assert RecoveryCaseRepository(second).lock("rc_0") is None
        first.commit()
        assert RecoveryCaseRepository(second).lock("rc_0") is not None


def test_two_workers_send_each_customer_one_link(db) -> None:
    _, factory = db
    add_cases(factory, 10)
    razorpay = FakeRazorpay()
    start_together = Barrier(2)

    def make_service(session):
        return RecoveryService(
            session,
            settings=AgentSettings(),
            razorpay_client=razorpay,
            probability_model=OnlyLinksWork(),
            clock=lambda: NOON_IN_INDIA,
        )

    def worker(_):
        start_together.wait(timeout=10)
        return run_due_cases(factory, make_service)

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(worker, range(2))

    assert sorted(first + second) == [f"rc_{number}" for number in range(10)]
    assert len(razorpay.references) == len(set(razorpay.references)) == 10
    with factory() as session:
        statuses = {case.status for case in RecoveryCaseRepository(session).list_recent()}
    assert statuses == {RecoveryCaseStatus.ACTION_EXECUTED}


# -- payments that arrive while the agent is working ---------------------------


def send_webhook(factory, event: str, payload: dict) -> str | None:
    body = json.dumps(
        {"event": event, "account_id": "merchant_1", "created_at": 1, "payload": payload}
    ).encode()
    with session_scope(factory) as session:
        return (
            RazorpayWebhookProcessor(
                session, settings=RazorpayWebhookSettings(webhook_secret=SECRET)
            )
            .process(
                body,
                signature=hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest(),
                razorpay_event_id=None,
            )
            .case_id
        )


def payment_captured(factory) -> str | None:
    payment = {
        "id": "pay_1",
        "status": "captured",
        "amount": 500000,
        "currency": "INR",
        "customer_id": "cust_0",
        "notes": {"recoverai_case_id": "rc_0"},
    }
    return send_webhook(factory, "payment.captured", {"payment": {"entity": payment}})


def link_paid(factory, reference_id: str) -> str | None:
    link = {
        "id": "plink_1",
        "status": "paid",
        "reference_id": reference_id,
        "amount": 500000,
        "amount_paid": 500000,
    }
    return send_webhook(factory, "payment_link.paid", {"payment_link": {"entity": link}})


class PaidDuringTheCall(FakeRazorpay):
    """The customer pays while Razorpay is still answering the agent."""

    def __init__(self, pool, pay) -> None:
        super().__init__()
        self.pool, self.pay, self.cancelled = pool, pay, []

    def create_payment_link(self, request):
        self.webhook = self.pool.submit(self.pay, request.reference_id)
        wait([self.webhook], timeout=1)
        return super().create_payment_link(request)

    def cancel_payment_link(self, payment_link_id):
        self.cancelled.append(payment_link_id)


def agent(session, razorpay) -> RecoveryService:
    return RecoveryService(
        session,
        settings=AgentSettings(),
        razorpay_client=razorpay,
        probability_model=OnlyLinksWork(),
        clock=lambda: NOON_IN_INDIA,
    )


def assert_fully_recovered(factory) -> None:
    with factory() as session:
        case = RecoveryCaseRepository(session).get("rc_0")
    assert (case.status, case.recovered_amount) == (RecoveryCaseStatus.RECOVERED, Decimal("5000"))


def test_payment_during_a_razorpay_call_is_kept_and_the_new_link_is_cancelled(db) -> None:
    _, factory = db
    add_cases(factory, 1)

    with ThreadPoolExecutor(1) as pool:
        razorpay = PaidDuringTheCall(pool, lambda _: payment_captured(factory))
        with session_scope(factory) as session:
            agent(session, razorpay).start("rc_0")
        assert razorpay.webhook.result(timeout=10) == "rc_0"
    with session_scope(factory) as session:
        agent(session, razorpay).settle("rc_0")

    assert_fully_recovered(factory)
    assert razorpay.cancelled == ["plink_1"]


def test_link_paid_before_the_agent_saved_its_id_is_not_ignored(db) -> None:
    _, factory = db
    add_cases(factory, 1)

    with ThreadPoolExecutor(1) as pool:
        razorpay = PaidDuringTheCall(pool, lambda reference: link_paid(factory, reference))
        with session_scope(factory) as session:
            agent(session, razorpay).start("rc_0")
        assert razorpay.webhook.result(timeout=10) == "rc_0"

    assert_fully_recovered(factory)


def test_no_link_is_sent_if_the_customer_pays_just_before_the_call(db) -> None:
    _, factory = db
    add_cases(factory, 1)
    razorpay = FakeRazorpay()

    with session_scope(factory) as session:
        save_plan = session.commit

        def save_plan_then_customer_pays():
            save_plan()
            session.commit = save_plan
            payment_captured(factory)

        session.commit = save_plan_then_customer_pays
        agent(session, razorpay).start("rc_0")

    assert razorpay.references == []
    assert_fully_recovered(factory)


def test_a_waiting_webhook_does_not_freeze_the_server(db, monkeypatch) -> None:
    _, factory = db
    add_cases(factory, 1)
    monkeypatch.setenv("RAZORPAY_WEBHOOK_SECRET", SECRET)
    body = json.dumps(
        {
            "event": "payment.captured",
            "account_id": "merchant_1",
            "created_at": 1,
            "payload": {
                "payment": {
                    "entity": {
                        "id": "pay_1",
                        "status": "captured",
                        "amount": 500000,
                        "currency": "INR",
                        "notes": {"recoverai_case_id": "rc_0"},
                    }
                }
            },
        }
    ).encode()
    signature = hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()

    def session_for_request():
        with session_scope(factory) as session:
            yield session

    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with factory() as worker:
                RecoveryCaseRepository(worker).lock("rc_0")
                release = Timer(3, worker.rollback)
                release.start()
                webhook = asyncio.create_task(
                    client.post(
                        "/webhooks/razorpay",
                        content=body,
                        headers={"x-razorpay-signature": signature},
                    )
                )
                await asyncio.sleep(0.5)
                assert not webhook.done()
                assert (await client.get("/health")).status_code == 200
                assert not webhook.done(), "The server only answered once the lock was released."
                release.join()
                assert (await webhook).status_code == 200

    app.dependency_overrides[get_db_session] = session_for_request
    app.dependency_overrides[get_agent_runner] = lambda: lambda factory, case_id: None
    try:
        asyncio.run(scenario())
    finally:
        app.dependency_overrides.clear()
    assert_fully_recovered(factory)
