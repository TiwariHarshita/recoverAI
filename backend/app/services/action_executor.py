from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from app.domain.actions import RecoveryAction
from app.domain.customer import Customer
from app.domain.enums import (
    ActionStatus,
    CommunicationChannel,
    RecoveryActionType,
    RecoveryCaseStatus,
)
from app.domain.recovery_case import RecoveryCase
from app.integrations.razorpay import (
    PaymentLinkCustomer,
    PaymentLinkRequest,
    RazorpayAuthenticationError,
    RazorpayClient,
    RazorpayConfigurationError,
    RazorpayIntegrationError,
)
from app.services.messages import build_message

if TYPE_CHECKING:
    from app.db.repositories import RecoveryActionRepository, RecoveryCaseRepository


# Razorpay cannot charge a customer again without their approval, so every
# action that asks for money becomes a fresh Payment Link.
PAYMENT_LINK_ACTIONS = {
    RecoveryActionType.IMMEDIATE_RETRY,
    RecoveryActionType.CREATE_PAYMENT_LINK,
    RecoveryActionType.REQUEST_NEW_PAYMENT_METHOD,
    RecoveryActionType.SEND_REMINDER,
    RecoveryActionType.OFFER_PARTIAL_PAYMENT,
    RecoveryActionType.REQUEST_PROMISE_TO_PAY,
}

_TERMINAL_ACTION_STATUSES = {
    ActionStatus.BLOCKED,
    ActionStatus.FAILED,
    ActionStatus.CANCELLED,
}


class RecoveryActionExecutor:
    """Carry out an action that was already selected and policy-checked.

    This class does not diagnose, rank, approve or re-check policy. A
    ``PROPOSED`` action runs only when ``RecoveryCase.selected_action_id``
    proves it was chosen upstream.
    """

    def __init__(
        self,
        *,
        case_repository: RecoveryCaseRepository,
        action_repository: RecoveryActionRepository,
        razorpay_client: RazorpayClient | None = None,
        clock: Callable[[], datetime] | None = None,
        notify_customers: bool = False,
    ) -> None:
        self.case_repository = case_repository
        self.action_repository = action_repository
        self.razorpay_client = razorpay_client
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.notify_customers = notify_customers

    def execute(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
        *,
        customer: Customer | None = None,
    ) -> RecoveryAction:
        self._validate_identity(recovery_case, action)

        if action.action_type == RecoveryActionType.DELAYED_RETRY:
            if action.status == ActionStatus.SCHEDULED:
                return action
        elif action.status == ActionStatus.EXECUTED:
            return action

        self._validate_execution_gate(recovery_case, action)

        if action.action_type in PAYMENT_LINK_ACTIONS:
            return self._create_payment_link(recovery_case, action, customer)
        if action.action_type == RecoveryActionType.DELAYED_RETRY:
            return self._schedule_delayed_retry(recovery_case, action)
        if action.action_type == RecoveryActionType.WAIT:
            return self._record_wait(recovery_case, action)
        if action.action_type == RecoveryActionType.ESCALATE_TO_HUMAN:
            return self._record_escalation(recovery_case, action)
        if action.action_type == RecoveryActionType.STOP:
            return self._record_stop(recovery_case, action)

        raise ValueError(f"Unsupported recovery action: {action.action_type.value}")

    def execute_scheduled(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
        *,
        customer: Customer | None = None,
    ) -> RecoveryAction:
        """Run a scheduled action whose time has come."""
        self._validate_identity(recovery_case, action)
        if action.status == ActionStatus.EXECUTED:
            return action
        if action.status != ActionStatus.SCHEDULED or action.scheduled_for is None:
            raise ValueError("Only a SCHEDULED RecoveryAction can be released.")
        if self._now() < action.scheduled_for:
            raise ValueError("RecoveryAction is not due yet.")

        action.status = ActionStatus.APPROVED
        self._validate_execution_gate(recovery_case, action)
        if action.action_type in PAYMENT_LINK_ACTIONS | {RecoveryActionType.DELAYED_RETRY}:
            return self._create_payment_link(recovery_case, action, customer)
        return self.execute(recovery_case, action, customer=customer)

    def fetch_payment(self, payment_id: str) -> dict[str, Any]:
        return self._client().fetch_payment(payment_id)

    def cancel_payment_link(self, payment_link_id: str) -> None:
        self._client().cancel_payment_link(payment_link_id)

    @staticmethod
    def _validate_identity(recovery_case: RecoveryCase, action: RecoveryAction) -> None:
        if action.case_id != recovery_case.id:
            raise ValueError("RecoveryAction does not belong to the supplied RecoveryCase.")
        if recovery_case.selected_action_id != action.id:
            raise ValueError(
                "RecoveryAction is not the action selected upstream for this RecoveryCase."
            )

    @staticmethod
    def _validate_execution_gate(
        recovery_case: RecoveryCase,
        action: RecoveryAction,
    ) -> None:
        if action.status == ActionStatus.REQUIRES_APPROVAL:
            raise ValueError("RecoveryAction still requires authoritative human approval.")
        if action.status in _TERMINAL_ACTION_STATUSES:
            raise ValueError(
                f"RecoveryAction with status {action.status.value} cannot be executed."
            )
        if action.status == ActionStatus.SCHEDULED:
            raise ValueError(
                "Scheduled actions run through execute_scheduled() once they are due."
            )
        if action.status not in {ActionStatus.PROPOSED, ActionStatus.APPROVED}:
            raise ValueError(
                f"RecoveryAction with status {action.status.value} is not executable."
            )
        if recovery_case.status in {
            RecoveryCaseStatus.RECOVERED,
            RecoveryCaseStatus.STOPPED,
        }:
            raise ValueError(
                f"RecoveryCase with status {recovery_case.status.value} cannot execute a new action."
            )

    def _now(self) -> datetime:
        value = self.clock()
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Execution clock must return a timezone-aware datetime.")
        return value

    @staticmethod
    def _amount_to_subunits(amount: Decimal) -> int:
        if amount <= 0:
            raise ValueError("Payment Link amount must be greater than zero.")
        subunits = amount * Decimal("100")
        if subunits != subunits.to_integral_value():
            raise ValueError("Payment Link amount cannot contain fractions below one subunit.")
        return int(subunits)

    def _payment_link_request(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
        customer: Customer | None = None,
    ) -> PaymentLinkRequest:
        # Never ask for more than is still owed.
        amount = recovery_case.amount_at_risk - recovery_case.recovered_amount
        if action.amount is not None:
            amount = min(amount, action.amount)
        email = customer.email if customer else None
        phone = customer.phone if customer else None
        may_notify = (
            self.notify_customers and customer is not None and not customer.do_not_contact
        )
        return PaymentLinkRequest(
            amount_subunits=self._amount_to_subunits(amount),
            currency=recovery_case.currency.upper(),
            description=f"RecoverAI recovery for case {recovery_case.id}",
            reference_id=action.id,
            customer=PaymentLinkCustomer(email=email, contact=phone) if may_notify else None,
            notify_sms=bool(
                may_notify and phone and action.channel == CommunicationChannel.SMS
            ),
            notify_email=bool(
                may_notify and email and action.channel == CommunicationChannel.EMAIL
            ),
            reminder_enable=False,
            accept_partial=action.action_type == RecoveryActionType.OFFER_PARTIAL_PAYMENT,
            notes={
                "recoverai_case_id": recovery_case.id,
                "recoverai_action_id": action.id,
            },
        )

    def _client(self) -> RazorpayClient:
        if self.razorpay_client is None:
            self.razorpay_client = RazorpayClient()
        return self.razorpay_client

    def _create_or_find_link(
        self, request: PaymentLinkRequest, action: RecoveryAction
    ) -> dict[str, Any]:
        """Create the link. If that fails, check whether Razorpay made it anyway.

        A reply can be lost after the link was created. Razorpay then refuses the
        same reference again, so the existing link has to be found and used.
        """
        try:
            return self._client().create_payment_link(request)
        except (RazorpayConfigurationError, RazorpayAuthenticationError):
            raise  # Nothing was created, and a lookup would fail in the same way.
        except RazorpayIntegrationError as exc:
            # Until a lookup finds it, a link may exist that we do not know about.
            action.metadata = {**action.metadata, "link_unclear": True}
            try:
                link = self._client().find_payment_link(action.id)
            except RazorpayIntegrationError:
                link = None
            if link is None or link.get("status") in {"cancelled", "expired"}:
                raise exc
            return link

    def close_unclear_link(self, action: RecoveryAction) -> None:
        """Cancel a link that may have been created without us hearing back."""
        link = self._client().find_payment_link(action.id)
        if link and link.get("status") in {"created", "partially_paid"}:
            self.cancel_payment_link(str(link["id"]))

    def _create_payment_link(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
        customer: Customer | None = None,
    ) -> RecoveryAction:
        request = self._payment_link_request(recovery_case, action, customer)
        now = self._now()

        try:
            payload = self._create_or_find_link(request, action)
            payment_link_id = str(payload.get("id") or "").strip()
            if not payment_link_id.startswith("plink_"):
                raise RazorpayIntegrationError(
                    "Razorpay Payment Link response did not contain a valid plink_ id."
                )
        except RazorpayIntegrationError as exc:
            action.status = ActionStatus.FAILED
            action.metadata = {
                **action.metadata,
                "execution_error_type": type(exc).__name__,
                "execution_error": str(exc),
            }
            recovery_case.updated_at = now
            self._persist(recovery_case, action)
            raise

        action.status = ActionStatus.EXECUTED
        action.executed_at = now
        action.metadata = {
            **{key: value for key, value in action.metadata.items() if key != "link_unclear"},
            "razorpay_payment_link_id": payment_link_id,
            "razorpay_payment_link_short_url": payload.get("short_url"),
            "razorpay_payment_link_status": payload.get("status"),
            "message": build_message(
                action.action_type,
                amount=Decimal(request.amount_subunits) / 100,
                currency=request.currency,
                link=str(payload.get("short_url") or ""),
            ),
            "customer_notified": request.notify_sms or request.notify_email,
        }
        recovery_case.status = RecoveryCaseStatus.ACTION_EXECUTED
        recovery_case.updated_at = now
        self._persist(recovery_case, action)
        return action

    def _schedule_delayed_retry(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
    ) -> RecoveryAction:
        if action.scheduled_for is None:
            raise ValueError(
                "DELAYED_RETRY requires scheduled_for to be decided first."
            )
        if action.scheduled_for.tzinfo is None or action.scheduled_for.utcoffset() is None:
            raise ValueError("DELAYED_RETRY scheduled_for must be timezone-aware.")

        now = self._now()
        action.status = ActionStatus.SCHEDULED
        action.executed_at = None
        action.metadata = {
            **action.metadata,
            "execution_mode": "scheduled_state_only",
        }
        recovery_case.status = RecoveryCaseStatus.ACTION_SCHEDULED
        recovery_case.updated_at = now
        self._persist(recovery_case, action)
        return action

    def _record_wait(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
    ) -> RecoveryAction:
        now = self._now()
        action.status = ActionStatus.EXECUTED
        action.executed_at = now
        action.metadata = {
            **action.metadata,
            "execution_mode": "no_external_side_effect",
        }
        recovery_case.status = RecoveryCaseStatus.WAITING_CUSTOMER
        recovery_case.updated_at = now
        self._persist(recovery_case, action)
        return action

    def _record_escalation(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
    ) -> RecoveryAction:
        now = self._now()
        action.status = ActionStatus.EXECUTED
        action.executed_at = now
        action.metadata = {
            **action.metadata,
            "execution_mode": "human_escalation_state",
        }
        recovery_case.status = RecoveryCaseStatus.ESCALATED
        recovery_case.updated_at = now
        self._persist(recovery_case, action)
        return action

    def _record_stop(
        self,
        recovery_case: RecoveryCase,
        action: RecoveryAction,
    ) -> RecoveryAction:
        now = self._now()
        action.status = ActionStatus.EXECUTED
        action.executed_at = now
        action.metadata = {
            **action.metadata,
            "execution_mode": "stop_state",
        }
        recovery_case.status = RecoveryCaseStatus.STOPPED
        recovery_case.updated_at = now
        recovery_case.closed_at = now
        self._persist(recovery_case, action)
        return action

    def _persist(self, recovery_case: RecoveryCase, action: RecoveryAction) -> None:
        self.case_repository.save(recovery_case)
        self.action_repository.save(action)
