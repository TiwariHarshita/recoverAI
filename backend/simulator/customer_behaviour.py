"""How simulated customers react to being contacted more than once.

Every number here is an assumption, not a measurement. That is why there are
three versions: a method is only worth trusting if it does well in all of them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from app.domain.enums import RecoveryActionType


@dataclass(frozen=True)
class CustomerBehaviour:
    name: str

    # Share of a customer's willingness to pay lost after one recent contact.
    fatigue: float = 0.0

    # Some customers are easily annoyed, and lose more.
    easily_tired_share: float = 0.0
    easily_tired_fatigue: float = 0.0

    # After this many days, a contact annoys the customer half as much.
    half_forgotten_days: float = 4.0

    # Some customers take longer to pay, even when they are going to.
    slow_payer_share: float = 0.0
    slow_payer_delay: float = 1.0

    # Chance of opting out after an unanswered contact. Each recent contact adds to it.
    opt_out_per_contact: float = 0.0

    def willingness(
        self,
        customer_id: str,
        action_type: RecoveryActionType,
        contacts: Sequence[datetime],
        now: datetime,
    ) -> float:
        """What is left of the customer's willingness to pay, from 0 to 1."""
        if action_type == RecoveryActionType.WAIT:
            return 1.0  # Nobody is asking them for anything.
        loss = self.easily_tired_fatigue if self.is_easily_tired(customer_id) else self.fatigue
        if action_type == RecoveryActionType.ESCALATE_TO_HUMAN:
            loss /= 2  # A real conversation wears people out less than another message.
        left = 1.0
        for contacted_at in contacts:
            left *= 1 - loss * self._freshness(contacted_at, now)
        return left

    def delay_multiplier(self, customer_id: str) -> float:
        slow = _draw(customer_id, "slow_payer") < self.slow_payer_share
        return self.slow_payer_delay if slow else 1.0

    def opt_out_chance(self, contacts: Sequence[datetime], now: datetime) -> float:
        """``contacts`` includes the one the customer has just ignored."""
        recent = sum(self._freshness(contacted_at, now) for contacted_at in contacts)
        return min(1.0, self.opt_out_per_contact * recent)

    def is_easily_tired(self, customer_id: str) -> bool:
        return _draw(customer_id, "easily_tired") < self.easily_tired_share

    def _freshness(self, contacted_at: datetime, now: datetime) -> float:
        days = max(0.0, (now - contacted_at).total_seconds() / 86400)
        return 0.5 ** (days / self.half_forgotten_days)


def _draw(customer_id: str, trait: str) -> float:
    """A fixed number from 0 to 1, so a customer keeps the same character every run."""
    digest = sha256(f"{customer_id}|{trait}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


# Customers never tire and never opt out. This is how the simulator always worked.
STEADY = CustomerBehaviour(name="steady")

TYPICAL = CustomerBehaviour(
    name="typical",
    fatigue=0.20,
    easily_tired_share=0.25,
    easily_tired_fatigue=0.45,
    half_forgotten_days=4,
    slow_payer_share=0.30,
    slow_payer_delay=1.8,
    opt_out_per_contact=0.02,
)

HARSH = CustomerBehaviour(
    name="harsh",
    fatigue=0.35,
    easily_tired_share=0.40,
    easily_tired_fatigue=0.65,
    half_forgotten_days=6,
    slow_payer_share=0.45,
    slow_payer_delay=2.0,
    opt_out_per_contact=0.05,
)

BEHAVIOURS = {item.name: item for item in (STEADY, TYPICAL, HARSH)}
