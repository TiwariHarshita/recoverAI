"""A keyless demo.

The agent, policy rules, model, database and signed webhooks are the real ones.
Only the merchants, customers, clock and Razorpay itself are simulated.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import heapq
import json
from datetime import datetime, timedelta
from decimal import Decimal
from threading import RLock
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.config import AgentSettings
from app.db.database import (
    Base,
    build_engine,
    build_session_factory,
    create_schema,
    drop_schema,
    session_scope,
)
from app.db.repositories import (
    AuditEventRepository,
    CustomerRepository,
    InvoiceRepository,
    MerchantPolicyRepository,
    PaymentRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
    SubscriptionRepository,
)
from app.domain.actions import RecoveryAction
from app.domain.audit import AuditEvent
from app.domain.enums import (
    ActionStatus,
    AuditActor,
    AuditEventType,
    RecoveryActionType,
    RecoveryCaseStatus,
)
from app.domain.recovery_case import RecoveryCase
from app.integrations.razorpay import PaymentLinkRequest, RazorpayAPIError
from app.integrations.razorpay_webhooks import RazorpayWebhookSettings
from app.policy import MerchantPolicyEngine
from app.services.recovery_service import RecoveryService, run_due_cases
from app.services.webhook_processor import RazorpayWebhookProcessor
from simulator.cases import SyntheticRecoveryScenario, generate_recovery_cases
from simulator.customer_behaviour import STEADY, CustomerBehaviour
from simulator.customers import generate_synthetic_population
from simulator.environment import RecoveryEnvironment


# Everything about the demo that changes as its clock moves, apart from the database.
CHANGING = (
    "razorpay", "environment", "pending", "simulated", "opted_out", "events", "customers", "now",
)
WEBHOOK_SECRET = "demo-only-webhook-secret"
CONTACTS = MerchantPolicyEngine.CUSTOMER_CONTACT_ACTIONS


class SimulatedRazorpay:
    """Payment Links with the same responses as the real API, plus outages."""

    def __init__(self) -> None:
        self.links: dict[str, dict[str, Any]] = {}
        self.outages: dict[str, int] = {}
        self.payments: dict[str, dict[str, Any]] = {}  # Payments that did not simply fail.

    def fetch_payment(self, payment_id: str) -> dict[str, Any]:
        return {"id": payment_id, "status": "failed", **self.payments.get(payment_id, {})}

    def create_payment_link(self, request: PaymentLinkRequest) -> dict[str, Any]:
        case_id = request.notes["recoverai_case_id"]
        if self.outages.get(case_id, 0) > 0:
            self.outages[case_id] -= 1
            raise RazorpayAPIError(
                "Razorpay is temporarily unavailable", status_code=503, error_code="SERVER_ERROR"
            )
        token = hashlib.sha256(str(request.reference_id).encode()).hexdigest()[:14]
        link = {
            "id": f"plink_{token}",
            "status": "created",
            "short_url": f"https://rzp.io/demo/{token[:7]}",
            "reference_id": request.reference_id,
            "amount": request.amount_subunits,
            "amount_paid": 0,
            "notes": dict(request.notes),
        }
        self.links[link["id"]] = link
        return dict(link)

    def find_payment_link(self, reference_id: str) -> dict[str, Any] | None:
        for link in self.links.values():
            if link["reference_id"] == reference_id:
                return dict(link)
        return None

    def cancel_payment_link(self, payment_link_id: str) -> dict[str, Any]:
        link = self.links[payment_link_id]
        if link["status"] == "paid":
            raise RazorpayAPIError("This link is already paid", status_code=400)
        link["status"] = "cancelled"
        return dict(link)


class DemoWorld:
    def __init__(
        self,
        *,
        cases: int = 60,
        seed: int = 2027,
        database_url: str = "sqlite+pysqlite:///recoverai_demo.db",
        probability_model: Any | None = None,
        behaviour: CustomerBehaviour = STEADY,
        settings: AgentSettings | None = None,
        service_class: type[RecoveryService] = RecoveryService,
        tick_minutes: int = 60,
        start_day: int = 0,
    ) -> None:
        self.case_count = cases
        self.seed = seed
        self.behaviour = behaviour
        self.lock = RLock()
        # Requests take turns using the demo. This can't be a thread lock, because
        # FastAPI may finish a request on a different thread from the one it began on.
        self.gate = asyncio.Lock()
        self.last_used: float | None = None  # When a visitor last used the demo.
        self.engine = build_engine(database_url)
        self.factory: sessionmaker[Session] = build_session_factory(self.engine)
        self.settings = settings or AgentSettings()
        self.service_class = service_class
        self.tick = timedelta(minutes=tick_minutes)
        self.model = probability_model
        self.start_day = start_day
        self.stories: dict[str, str] = {}
        self.opening: tuple[dict[str, Any], dict[str, list[dict[str, Any]]]] | None = None
        self.reset()

    # -- setup ---------------------------------------------------------

    def reset(self) -> None:
        with self.lock:
            drop_schema(self.engine)
            create_schema(self.engine)
            self.razorpay = SimulatedRazorpay()
            self.environment = RecoveryEnvironment(
                seed=self.seed + 2, behaviour=self.behaviour
            )
            self.pending: list[tuple[datetime, str, str, str]] = []
            self.simulated: set[str] = set()
            self.opted_out: set[str] = set()
            self.events = 0

            population = generate_synthetic_population(
                merchant_count=6, customers_per_merchant=40, seed=self.seed
            )
            batch = generate_recovery_cases(
                population,
                self.case_count,
                seed=self.seed + 1,
                reference_time=population.reference_time,
            )
            self.now: datetime = population.reference_time
            self.started_at = self.now
            self.merchants = {merchant.id: merchant for merchant in population.merchants}
            self.customers = {customer.id: customer for customer in population.customers}
            self.scenarios = {item.case.id: item for item in batch.scenarios if item.case.customer_id}
            self._store()

    def _store(self) -> None:
        with self._session() as session:
            for merchant in self.merchants.values():
                MerchantPolicyRepository(session).save(merchant.policy)
            for scenario in self.scenarios.values():
                case = scenario.case
                merchant = self.merchants[case.merchant_id]
                CustomerRepository(session).save(self.customers[case.customer_id])
                if scenario.payment:
                    PaymentRepository(session).save(scenario.payment)
                if scenario.subscription:
                    SubscriptionRepository(session).save(scenario.subscription)
                if scenario.invoice:
                    InvoiceRepository(session).save(scenario.invoice)
                case.metadata = {
                    **case.metadata,
                    "source": "demo",
                    "merchant_profile": {
                        "archetype": merchant.archetype.value,
                        "average_order_value": str(merchant.average_order_value),
                    },
                }
                RecoveryCaseRepository(session).save(case)
                AuditEventRepository(session).append(
                    AuditEvent(
                        case_id=case.id,
                        event_type=AuditEventType.CASE_CREATED,
                        actor=AuditActor.RAZORPAY,
                        message="Demo case created from a simulated Razorpay failure.",
                        created_at=case.created_at,
                    )
                )
        # Razorpay is "down" for a few cases, to show how the agent copes.
        for index, case_id in enumerate(sorted(self.scenarios)[:9:3]):
            self.razorpay.outages[case_id] = 2 if index else 5

    # -- running -------------------------------------------------------

    def service(self, session: Session) -> RecoveryService:
        return self.service_class(
            session,
            settings=self.settings,
            razorpay_client=self.razorpay,
            probability_model=self.model,
            clock=lambda: self.now,
        )

    def open(self) -> None:
        """Play up to the day this demo opens on, and keep a copy to go back to."""
        with self.lock:
            self.advance(24 * self.start_day)
            with self.engine.connect() as connection:
                rows = {
                    table.name: [dict(row) for row in connection.execute(table.select()).mappings()]
                    for table in Base.metadata.sorted_tables
                }
            state = copy.deepcopy({name: getattr(self, name) for name in CHANGING})
            self.opening = state, rows
            self.stories = self._find_stories()

    def _find_stories(self) -> dict[str, str]:
        """Real cases that each show one thing the agent does, for the dashboard to link to."""
        found: dict[str, list[RecoveryCase]] = {}
        with self._session() as session:
            actions = RecoveryActionRepository(session)
            for case in RecoveryCaseRepository(session).list_recent(limit=None):
                recovered = case.status == RecoveryCaseStatus.RECOVERED
                steps = self._steps(actions.list_for_case(case.id))
                if case.status == RecoveryCaseStatus.WAITING_APPROVAL:
                    story = "approval"
                elif recovered and steps == 1 and case.id in self.razorpay.outages:
                    story = "outage"
                elif recovered and steps > 1:
                    story = "second_try"
                elif (
                    case.status == RecoveryCaseStatus.STOPPED
                    and self.customers[case.customer_id].do_not_contact
                ):
                    story = "do_not_contact"
                else:
                    continue
                found.setdefault(story, []).append(case)
        return {
            story: max(cases, key=lambda case: (case.amount_at_risk, case.id)).id
            for story, cases in found.items()
        }

    @staticmethod
    def _steps(history: list[RecoveryAction]) -> int:
        return sum(
            action.status == ActionStatus.EXECUTED
            and action.action_type != RecoveryActionType.WAIT
            for action in history
        )

    def restart(self) -> None:
        """Go back to how the demo opened. Replaying those days is slow on a small server."""
        with self.lock:
            if self.opening is None:
                raise RuntimeError("Open the demo before restarting it.")
            state, rows = self.opening
            with self.engine.begin() as connection:
                for table in reversed(Base.metadata.sorted_tables):
                    connection.execute(table.delete())
                for table in Base.metadata.sorted_tables:
                    if rows[table.name]:
                        connection.execute(table.insert(), rows[table.name])
            for name, value in copy.deepcopy(state).items():
                setattr(self, name, value)

    def advance(self, hours: int, *, auto_approve: bool = False) -> None:
        """Move the clock in small steps, delivering payments as they happen."""
        with self.lock:
            end = self.now + timedelta(hours=hours)
            while True:
                self._deliver_payments()
                run_due_cases(self.factory, self.service)
                if auto_approve:
                    self._approve_all()
                self._simulate_customers()
                if self.now >= end:
                    return
                self.now += self.tick

    def _approve_all(self) -> None:
        with self._session() as session:
            service = self.service(session)
            for case in service.cases.list_recent(
                status=RecoveryCaseStatus.WAITING_APPROVAL, limit=None
            ):
                service.approve(case.id, approver="Batch run (automatic)")

    def simulate_customers(self) -> None:
        with self.lock:
            self._simulate_customers()

    def _simulate_customers(self) -> None:
        """Ask the simulator, once per completed action, whether it led to a payment."""
        with self._session() as session:
            cases = RecoveryCaseRepository(session)
            actions = RecoveryActionRepository(session)
            for case in cases.list_recent(limit=None):
                if case.status in {RecoveryCaseStatus.RECOVERED, RecoveryCaseStatus.STOPPED}:
                    continue
                history = actions.list_for_case(case.id)
                for action in history:
                    if action.status != ActionStatus.EXECUTED or action.id in self.simulated:
                        continue
                    self.simulated.add(action.id)
                    scenario = self.scenarios[case.id].model_copy(update={"case": case})
                    before = self._contacts(history, action)
                    attempt = action.model_copy(update={"status": ActionStatus.APPROVED})
                    outcome = self.environment.simulate_action(
                        scenario,
                        self.merchants[case.merchant_id],
                        self.customers[case.customer_id],
                        attempt,
                        now=self.now,
                        contacts=before,
                    )
                    if not outcome.success and action.action_type in CONTACTS:
                        self._maybe_opt_out(session, scenario, action, [*before, self.now])
                    if outcome.success and outcome.recovered_at:
                        heapq.heappush(
                            self.pending,
                            (
                                outcome.recovered_at,
                                case.id,
                                action.id,
                                str(outcome.recovered_amount_this_action),
                            ),
                        )

    @staticmethod
    def _contacts(history: list[RecoveryAction], current: RecoveryAction) -> list[datetime]:
        """When the customer was contacted about this case before the current action."""
        return [
            action.executed_at
            for action in history
            if action.id != current.id
            and action.action_type in CONTACTS
            and action.status == ActionStatus.EXECUTED
            and action.executed_at
        ]

    def _maybe_opt_out(
        self,
        session: Session,
        scenario: SyntheticRecoveryScenario,
        action: RecoveryAction,
        contacts: list[datetime],
    ) -> None:
        if not self.environment.opts_out(scenario, action, contacts=contacts, now=self.now):
            return
        customer_id = scenario.case.customer_id
        self.opted_out.add(customer_id)
        customer = self.customers[customer_id].model_copy(update={"do_not_contact": True})
        self.customers[customer_id] = customer
        CustomerRepository(session).save(customer)

    def _deliver_payments(self) -> None:
        while self.pending and self.pending[0][0] <= self.now:
            _, case_id, action_id, amount = heapq.heappop(self.pending)
            with self._session() as session:
                case = RecoveryCaseRepository(session).get(case_id)
                action = RecoveryActionRepository(session).get(action_id)
                if case is None or action is None or case.status in {
                    RecoveryCaseStatus.RECOVERED,
                    RecoveryCaseStatus.STOPPED,
                }:
                    continue
                link = self.razorpay.links.get(
                    str(action.metadata.get("razorpay_payment_link_id"))
                )
                if link is not None:
                    if link["status"] == "cancelled":
                        continue  # The customer was too late for this link.
                    paid = min(link["amount"], int(Decimal(amount) * 100))
                    link["amount_paid"] = paid
                    link["status"] = "paid" if paid >= link["amount"] else "partially_paid"
                    event, payload = f"payment_link.{link['status']}", {
                        "payment_link": {"entity": link}
                    }
                else:
                    # Nobody was sent a link: the customer paid on their own,
                    # or a person on the merchant's team collected it.
                    event, payload = "payment.captured", {
                        "payment": {
                            "entity": {
                                "id": f"pay_demo_{action_id[-12:]}",
                                "status": "captured",
                                "amount": int(Decimal(amount) * 100),
                                "currency": case.currency,
                                "customer_id": case.customer_id,
                                "notes": {"recoverai_case_id": case_id},
                            }
                        }
                    }
                self._webhook(session, case.merchant_id, event, payload)
                self.service(session).settle(case_id)

    def _webhook(self, session: Session, account_id: str, event: str, payload: dict) -> None:
        self.events += 1
        body = json.dumps(
            {
                "event": event,
                "account_id": account_id,
                "created_at": int(self.now.timestamp()),
                "payload": payload,
            }
        ).encode()
        RazorpayWebhookProcessor(
            session,
            settings=RazorpayWebhookSettings(webhook_secret=WEBHOOK_SECRET),
            clock=lambda: self.now,
        ).process(
            body,
            signature=hmac.new(WEBHOOK_SECRET.encode(), body, hashlib.sha256).hexdigest(),
            razorpay_event_id=f"evt_demo_{self.events}",
        )

    def _session(self):
        return session_scope(self.factory)

    def status(self) -> dict[str, Any]:
        return {
            "now": self.now.isoformat(),
            "day": (self.now - self.started_at).days,
            "cases": len(self.scenarios),
        }
