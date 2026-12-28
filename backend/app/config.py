from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BACKEND_DIR / "artifacts" / "models" / "catboost_recovery.cbm"
STEP_MODEL_PATH = BACKEND_DIR / "artifacts" / "models" / "step_chance.joblib"
EVALUATION_PATH = BACKEND_DIR / "artifacts" / "evaluation" / "batch_evaluation.json"
BATCH_RUN_PATH = BACKEND_DIR / "artifacts" / "evaluation" / "agent_batch_run.json"
DECISIONS_PATH = BACKEND_DIR / "artifacts" / "evaluation" / "decision_comparison.json"


def _flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def demo_mode() -> bool:
    return _flag("RECOVERAI_DEMO")


def demo_start_day() -> int:
    """How many days of the demo have already happened when it opens."""
    return min(30, max(0, int(os.getenv("RECOVERAI_DEMO_START_DAY") or 0)))


def public_url() -> str | None:
    """Where the app is hosted. Render sets this itself; it is empty on your own computer."""
    return (os.getenv("RENDER_EXTERNAL_URL") or "").strip() or None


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

    # "plan" compares whole sequences of steps. "one_step" only looks at the next one.
    decisions: str = "plan"

    # Off by default: links are created but Razorpay does not message anyone.
    notify_customers: bool = False

    # Used until a merchant has its own history.
    merchant_archetype: str = "ecommerce"

    def __post_init__(self) -> None:
        if self.decisions not in {"one_step", "plan"}:
            raise ValueError(f"Unknown way of deciding: {self.decisions!r}. Use one_step or plan.")

    @classmethod
    def from_env(cls) -> "AgentSettings":
        return cls(
            notify_customers=_flag("RECOVERAI_NOTIFY_CUSTOMERS"),
            decisions=os.getenv("RECOVERAI_DECISIONS", cls.decisions),
            merchant_archetype=os.getenv("RECOVERAI_MERCHANT_ARCHETYPE", "ecommerce"),
        )
