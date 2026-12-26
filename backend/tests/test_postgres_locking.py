"""Two workers must never act on the same case. Only a real PostgreSQL can prove it."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from threading import Barrier

import numpy as np
import pytest

from app.config import AgentSettings
from app.db.repositories import RecoveryCaseRepository
from app.domain.enums import CaseType, RecoveryCaseStatus
from app.domain.recovery_case import RecoveryCase
from app.services.recovery_service import RecoveryService, run_due_cases


pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_DATABASE_URL", "").startswith("postgresql"),
    reason="Set TEST_DATABASE_URL to a PostgreSQL database.",
)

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


class SameChanceForAll:
    def predict_recovery_probability(self, frame):
        return np.full(len(frame), 0.5)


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
            probability_model=SameChanceForAll(),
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
