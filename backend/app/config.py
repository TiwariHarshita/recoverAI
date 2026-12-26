from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BACKEND_DIR / "artifacts" / "models" / "catboost_recovery.cbm"
EVALUATION_PATH = BACKEND_DIR / "artifacts" / "evaluation" / "batch_evaluation.json"
BATCH_RUN_PATH = BACKEND_DIR / "artifacts" / "evaluation" / "agent_batch_run.json"


def _flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def demo_mode() -> bool:
    return _flag("RECOVERAI_DEMO")


def api_key() -> str | None:
    return (os.getenv("RECOVERAI_API_KEY") or "").strip() or None


@dataclass(frozen=True)
class AgentSettings:
    """Limits that keep the agent bounded. Merchant policy can only be stricter."""

    # Stop after this many recovery steps on one case (waiting is not a step).
    max_steps_per_case: int = 3

    # How long to wait for a payment before planning the next step.
    follow_up_hours: int = 48
    wait_hours: int = 24
    delayed_retry_hours: int = 24

    # Razorpay outages: try the same action again, then hand over to a person.
    max_execution_failures: int = 3
    execution_retry_minutes: int = 15

    # When automation runs out, amounts from here up go to a person.
    escalation_minimum: Decimal = Decimal("2000")

    # Off by default: links are created but Razorpay does not message anyone.
    notify_customers: bool = False

    # Used until a merchant has its own history.
    merchant_archetype: str = "ecommerce"

    @classmethod
    def from_env(cls) -> "AgentSettings":
        return cls(
            notify_customers=_flag("RECOVERAI_NOTIFY_CUSTOMERS"),
            merchant_archetype=os.getenv("RECOVERAI_MERCHANT_ARCHETYPE", "ecommerce"),
        )
