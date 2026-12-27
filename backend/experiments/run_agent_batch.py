"""Run the whole agent on a batch of simulated cases and record what it recovered.

    python -m experiments.run_agent_batch --cases 200

Approvals are given automatically here so that every case can finish.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

from app.config import BATCH_RUN_PATH
from app.db.repositories import (
    AuditEventRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from app.domain.actions import RecoveryAction
from app.domain.enums import ActionStatus, AuditEventType, RecoveryActionType, RecoveryCaseStatus
from demo.world import DemoWorld
from simulator import BEHAVIOURS


def do_nothing_baseline(world: DemoWorld) -> Decimal:
    """Expected amount customers would have paid without any recovery work."""
    total = Decimal("0")
    for scenario in world.scenarios.values():
        case = scenario.case
        probability = world.environment.recovery_probability(
            scenario=scenario,
            merchant=world.merchants[case.merchant_id],
            customer=world.customers[case.customer_id],
            action=RecoveryAction(case_id=case.id, action_type=RecoveryActionType.WAIT),
            now=world.started_at,
        )
        total += case.amount_at_risk * Decimal(str(probability))
    return total


def summarise(world: DemoWorld) -> dict:
    statuses: Counter[str] = Counter()
    executed: Counter[str] = Counter()
    recovered = {"payment_link": Decimal("0"), "person": Decimal("0"), "unprompted": Decimal("0")}
    at_risk = Decimal("0")
    audit_events = failed_calls = approvals = most_steps = live_links_after_close = 0

    with world.factory() as session:
        for case in RecoveryCaseRepository(session).list_recent(limit=None):
            statuses[case.status.value] += 1
            at_risk += case.amount_at_risk
            actions = RecoveryActionRepository(session).list_for_case(case.id)
            done = [item for item in actions if item.status == ActionStatus.EXECUTED]
            executed.update(item.action_type.value for item in done)
            most_steps = max(
                most_steps,
                sum(1 for item in done if item.action_type != RecoveryActionType.WAIT),
            )
            by_link = min(
                case.recovered_amount,
                sum((Decimal(item.metadata.get("amount_paid", "0")) for item in actions), Decimal("0")),
            )
            rest = case.recovered_amount - by_link
            recovered["payment_link"] += by_link
            by_person = any(
                item.action_type == RecoveryActionType.ESCALATE_TO_HUMAN for item in done
            )
            recovered["person" if by_person else "unprompted"] += rest

            events = AuditEventRepository(session).list_for_case(case.id)
            audit_events += len(events)
            failed_calls += sum(e.event_type == AuditEventType.ACTION_FAILED for e in events)
            approvals += sum(e.event_type == AuditEventType.APPROVAL_REQUESTED for e in events)
            if case.status in {
                RecoveryCaseStatus.RECOVERED,
                RecoveryCaseStatus.STOPPED,
                RecoveryCaseStatus.ESCALATED,
            }:
                live_links_after_close += sum(
                    1
                    for item in actions
                    if world.razorpay.links.get(
                        str(item.metadata.get("razorpay_payment_link_id")), {}
                    ).get("status")
                    in {"created", "partially_paid"}
                )

    total = sum(recovered.values(), Decimal("0"))
    baseline = do_nothing_baseline(world)
    return {
        "cases": sum(statuses.values()),
        "amount_at_risk": str(at_risk),
        "recovered_amount": str(total),
        "recovery_rate": round(float(total / at_risk), 4),
        "recovered_by": {key: str(value) for key, value in recovered.items()},
        "do_nothing_expected": str(baseline.quantize(Decimal("0.01"))),
        "do_nothing_rate": round(float(baseline / at_risk), 4),
        "statuses": dict(statuses),
        "executed_actions": dict(executed),
        "most_steps_on_one_case": most_steps,
        "approvals_requested": approvals,
        "failed_razorpay_calls": failed_calls,
        "live_links_after_close": live_links_after_close,
        "audit_events": audit_events,
        "customers_opted_out": len(world.opted_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3001, 3002, 3003])
    parser.add_argument("--output", type=Path, default=BATCH_RUN_PATH)
    parser.add_argument("--customers", choices=sorted(BEHAVIOURS), default="steady")
    args = parser.parse_args()

    runs = []
    for seed in args.seeds:
        with tempfile.TemporaryDirectory() as folder:
            world = DemoWorld(
                cases=args.cases,
                seed=seed,
                database_url=f"sqlite+pysqlite:///{folder}/batch.db",
                behaviour=BEHAVIOURS[args.customers],
            )
            world.advance(24 * 50, auto_approve=True)
            run = {"seed": seed, "customers": args.customers, **summarise(world)}
            world.engine.dispose()
        runs.append(run)
        print(json.dumps(run, indent=2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"simulated": True, "approvals": "automatic", "runs": runs}, indent=2) + "\n"
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
