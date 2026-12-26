from __future__ import annotations

from decimal import Decimal

from sqlalchemy.orm import Session

from app.db.repositories import (
    CustomerRepository,
    InvoiceRepository,
    MerchantPolicyRepository,
    PaymentRepository,
    SubscriptionRepository,
)
from app.domain.action_scoring import MerchantScoringProfile, RecoverySourceContext
from app.domain.customer import Customer
from app.domain.enums import PaymentStatus
from app.domain.policies import MerchantPolicy
from app.domain.recovery_case import RecoveryCase


# Neutral starting point for a customer we have never seen: the simulator's
# average success rate, counted as five earlier payments.
PRIOR_SUCCESS_RATE = 0.835
PRIOR_PAYMENTS = 5


class RecoveryContextBuilder:
    """Collect the stored facts the policy engine and the model need."""

    def __init__(self, session: Session, *, default_archetype: str = "ecommerce") -> None:
        self.customers = CustomerRepository(session)
        self.payments = PaymentRepository(session)
        self.subscriptions = SubscriptionRepository(session)
        self.invoices = InvoiceRepository(session)
        self.policies = MerchantPolicyRepository(session)
        self.default_archetype = default_archetype

    def ensure_customer(self, case: RecoveryCase) -> Customer:
        """Return the stored customer, or build one from payment history."""
        if case.customer_id is None:
            # Guest checkout: give this payer a stable id of their own.
            case.customer_id = f"guest_{case.payment_id or case.id}"

        customer = self.customers.get(case.customer_id)
        if customer is not None and customer.merchant_id == case.merchant_id:
            return customer

        history = self.payments.list_for_customer(case.merchant_id, case.customer_id)
        paid = [row for row in history if row.status == PaymentStatus.CAPTURED.value]
        failed = [row for row in history if row.status == PaymentStatus.FAILED.value]
        seen = len(paid) + len(failed)

        payment = self.payments.get(case.payment_id) if case.payment_id else None
        raw = payment.raw_payload if payment is not None else {}
        customer = Customer(
            id=case.customer_id,
            merchant_id=case.merchant_id,
            email=raw.get("email") or None,
            phone=raw.get("contact") or None,
            created_at=min((row.created_at for row in history), default=case.created_at),
            lifetime_value=sum((row.amount for row in paid), Decimal("0")),
            successful_payments=len(paid),
            failed_payments=len(failed),
            historical_payment_success_rate=(
                (len(paid) + PRIOR_SUCCESS_RATE * PRIOR_PAYMENTS) / (seen + PRIOR_PAYMENTS)
            ),
            preferred_payment_method=case.payment_method,
        )
        return self.customers.save(customer)

    def merchant_policy(self, merchant_id: str) -> MerchantPolicy:
        return self.policies.get(merchant_id) or MerchantPolicy(merchant_id=merchant_id)

    def merchant_profile(self, case: RecoveryCase) -> MerchantScoringProfile:
        stored = case.metadata.get("merchant_profile") or {}
        average = stored.get("average_order_value") or self.payments.average_amount(
            case.merchant_id
        )
        average = Decimal(str(average)) if average else case.amount_at_risk
        return MerchantScoringProfile(
            merchant_id=case.merchant_id,
            archetype=stored.get("archetype") or self.default_archetype,
            average_order_value=average if average > 0 else Decimal("1"),
        )

    def source(self, case: RecoveryCase) -> RecoverySourceContext:
        payment = self.payments.get(case.payment_id) if case.payment_id else None
        subscription = (
            self.subscriptions.get(case.subscription_id) if case.subscription_id else None
        )
        invoice = self.invoices.get(case.invoice_id) if case.invoice_id else None
        return RecoverySourceContext(
            bank=payment.bank if payment else None,
            payment_attempt_number=payment.attempt_number if payment else None,
            subscription_retry_count=subscription.retry_count if subscription else None,
            mandate_active=subscription.mandate_active if subscription else None,
            invoice_days_overdue=invoice.days_overdue if invoice else None,
        )
