"""Run the whole agent with different ways of deciding, on the same cases.

    python -m experiments.compare_decisions

Every method meets the same customers with the same luck, so differences come
from the decisions. Approvals are given automatically.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.config import DECISIONS_PATH, AgentSettings
from app.db.repositories import (
    AuditEventRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from app.domain.enums import ActionStatus, AuditEventType, RecoveryActionType
from app.services.action_selector import DEFAULT_RECOVERY_ECONOMICS
from app.services.recovery_service import RecoveryService
from demo.world import CONTACTS, DemoWorld
from simulator import BEHAVIOURS


PERSON = RecoveryActionType.ESCALATE_TO_HUMAN
DAYS = 60
ONE_STEP = AgentSettings(decisions="one_step")
PATIENT = AgentSettings(decisions="one_step", follow_up_hours=96)
SMALL = 5_000


class PersonLastService(RecoveryService):
    """The planner's simple rival: the best next step, but a person is always the last step."""

    def _decide(self, case, customer, diagnosis, candidates, history):
        others = [item for item in candidates if item.action_type not in {PERSON}]
        real = [item for item in others if item.action_type != RecoveryActionType.WAIT]
        steps = sum(
            item.status == ActionStatus.EXECUTED and item.action_type != RecoveryActionType.WAIT
            for item in history
        )
        follow_up = timedelta(hours=self.settings.follow_up_hours)
        last_chance = (
            steps + 1 >= self.settings.max_steps_per_case
            or not real
            or self.clock() + follow_up >= self._deadline(case)
        )
        person = [item for item in candidates if item.action_type == PERSON]
        return super()._decide(
            case, customer, diagnosis, person if last_chance and person else others, history
        )


@dataclass(frozen=True)
class Method:
    label: str
    settings: AgentSettings
    service: type[RecoveryService] = RecoveryService


METHODS = {
    "one_step": Method("One step at a time", ONE_STEP),
    "one_step_patient": Method("One step, waits 96 hours", PATIENT),
    "person_last": Method("Person last", ONE_STEP, PersonLastService),
    "person_last_patient": Method(
        "Person last, waits 96 hours", PATIENT, PersonLastService
    ),
    "planner": Method("Planner", AgentSettings(decisions="plan")),
}


def run(job: tuple[str, str, int, int]) -> list[dict[str, Any]]:
    customers, name, seed, cases = job
    method = METHODS[name]
    world = DemoWorld(
        cases=cases,
        seed=seed,
        database_url="sqlite+pysqlite:///:memory:",
        behaviour=BEHAVIOURS[customers],
        settings=method.settings,
        service_class=method.service,
        tick_minutes=120,
    )
    world.advance(24 * DAYS, auto_approve=True)
    rows = []
    with world.factory() as session:
        rules = world.service(session).context
        for case in RecoveryCaseRepository(session).list_recent(limit=None):
            done = [
                item
                for item in RecoveryActionRepository(session).list_for_case(case.id)
                if item.status == ActionStatus.EXECUTED
            ]
            window = timedelta(days=rules.merchant_policy(case.merchant_id).max_recovery_window_days)
            paid_at = [
                event.created_at
                for event in AuditEventRepository(session).list_for_case(case.id)
                if event.event_type == AuditEventType.PAYMENT_RECEIVED
            ]
            rows.append(
                {
                    "customers": customers,
                    "method": name,
                    "case": f"{seed}|{case.id}",
                    "at_risk": float(case.amount_at_risk),
                    "recovered": float(case.recovered_amount),
                    "late": bool(paid_at) and min(paid_at) > case.created_at + window,
                    "cost": sum(_cost(item.action_type, case.amount_at_risk) for item in done),
                    "messages": sum(item.action_type in CONTACTS for item in done),
                    "person": any(item.action_type == PERSON for item in done),
                    "opted_out": case.customer_id in world.opted_out,
                }
            )
    world.engine.dispose()
    return rows


def _cost(action: RecoveryActionType, amount: Decimal) -> float:
    rule = DEFAULT_RECOVERY_ECONOMICS.action_rules[action]
    return float(rule.direct_cost + rule.friction_rate * amount)


def summarise(rows: pd.DataFrame) -> dict[str, Any]:
    at_risk = rows["at_risk"].sum()
    return {
        "cases": len(rows),
        "money_recovered": round(rows["recovered"].sum() / at_risk, 4),
        "money_after_costs": round((rows["recovered"] - rows["cost"]).sum() / at_risk, 4),
        "cases_paid": round(float((rows["recovered"] > 0).mean()), 4),
        # Paid after the shop's window ended, through a link sent before it ended.
        "cases_paid_late": round(float(rows["late"].mean()), 4),
        "average_case": round(float((rows["recovered"] / rows["at_risk"]).mean()), 4),
        "messages_per_case": round(float(rows["messages"].mean()), 3),
        "handed_to_person": round(float(rows["person"].mean()), 4),
        "opted_out": int(rows["opted_out"].sum()),
    }


def difference(rows: pd.DataFrame, rival: str, samples: int = 4000) -> dict[str, float]:
    """Planner minus rival on the same cases, with the range that luck could explain."""
    planner = rows[rows["method"] == "planner"].set_index("case").sort_index()
    other = rows[rows["method"] == rival].set_index("case").loc[planner.index]
    gain = (planner["recovered"] - other["recovered"]).to_numpy()
    at_risk = planner["at_risk"].to_numpy()
    share = gain / at_risk
    picks = np.random.default_rng(7).integers(0, len(gain), size=(samples, len(gain)))
    money = gain[picks].sum(axis=1) / at_risk[picks].sum(axis=1)
    average = share[picks].mean(axis=1)
    result = {"money": gain.sum() / at_risk.sum(), "average_case": share.mean()}
    for name, values in (("money", money), ("average_case", average)):
        result[f"{name}_low"], result[f"{name}_high"] = np.percentile(values, [2.5, 97.5])
    return {name: round(float(value), 4) for name, value in result.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=100, help="cases in each run")
    parser.add_argument("--seeds", type=int, nargs="+", default=[10000, 10100, 10200])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--output", type=Path, default=DECISIONS_PATH)
    args = parser.parse_args()

    jobs = [
        (customers, method, seed, args.cases)
        for seed in args.seeds
        for customers in BEHAVIOURS
        for method in METHODS
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = pd.DataFrame([row for part in pool.map(run, jobs) for row in part])

    report: dict[str, Any] = {"simulated": True, "approvals": "automatic", "seeds": args.seeds}
    report["labels"] = {name: method.label for name, method in METHODS.items()}
    report |= {"results": {}, "planner_minus": {}, "money_recovered_by_size": {}}
    for customers, part in rows.groupby("customers", sort=False):
        results = {name: summarise(part[part["method"] == name]) for name in METHODS}
        gains = {name: difference(part, name) for name in METHODS if name != "planner"}
        small = part["at_risk"] < SMALL
        sizes = {
            size: {
                name: summarise(group[group["method"] == name])["money_recovered"]
                for name in METHODS
            }
            for size, group in ((f"under_{SMALL}", part[small]), (f"{SMALL}_or_more", part[~small]))
        }
        report["results"][customers] = results
        report["planner_minus"][customers] = gains
        report["money_recovered_by_size"][customers] = sizes
        print(f"\n{customers} customers")
        print(pd.DataFrame(results).T.to_string())
        print("Planner minus:")
        print(pd.DataFrame(gains).T.to_string())
        print("Money recovered by size:")
        print(pd.DataFrame(sizes).to_string())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
