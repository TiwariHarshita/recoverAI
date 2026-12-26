from __future__ import annotations

from decimal import Decimal

from app.domain.enums import RecoveryActionType


_TEMPLATES = {
    RecoveryActionType.IMMEDIATE_RETRY: (
        "Your payment of {amount} didn't go through. You can try again here: {link}"
    ),
    RecoveryActionType.DELAYED_RETRY: (
        "Your payment of {amount} is still pending. When you're ready, you can complete it here: {link}"
    ),
    RecoveryActionType.CREATE_PAYMENT_LINK: (
        "Your payment of {amount} wasn't completed. You can pay securely here: {link}"
    ),
    RecoveryActionType.REQUEST_NEW_PAYMENT_METHOD: (
        "We couldn't use your last payment method for {amount}. Please choose another one here: {link}"
    ),
    RecoveryActionType.SEND_REMINDER: (
        "A reminder that {amount} is still due. You can pay here: {link}"
    ),
    RecoveryActionType.OFFER_PARTIAL_PAYMENT: (
        "{amount} is still due. You can pay all of it, or part of it now, here: {link}"
    ),
    RecoveryActionType.REQUEST_PROMISE_TO_PAY: (
        "{amount} is still due. Reply with the date you expect to pay, or pay now here: {link}"
    ),
}


def format_amount(amount: Decimal, currency: str) -> str:
    symbol = "₹" if currency.upper() == "INR" else f"{currency.upper()} "
    return f"{symbol}{amount:,.2f}"


def build_message(
    action_type: RecoveryActionType,
    *,
    amount: Decimal,
    currency: str,
    link: str,
) -> str | None:
    """Fixed wording only, so the agent can never promise or threaten anything."""
    template = _TEMPLATES.get(action_type)
    if template is None:
        return None
    return template.format(amount=format_amount(amount, currency), link=link)
