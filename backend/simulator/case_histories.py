"""Complete case histories, from the first step to the last.

The older history has one action per case, so a model can't see what happens to
a customer after a first try fails. Here each case is followed until it is paid,
handed to a person, or nothing more is allowed.

Actions and waiting times are picked at random from what merchant policy allows.
That way every reasonable choice appears in the data, not only popular ones.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from random import Random
from typing import Any

import pandas as pd

from app.domain.actions import RecoveryAction
from app.domain.enums import ActionStatus, PolicyDecision, RecoveryActionType
from app.ml.inference_features import build_action_feature_row
from app.ml.step_chance import describe_history
from app.policy import MerchantPolicyEngine, PolicyContext
from app.services.candidate_actions import generate_candidate_actions
from app.services.diagnosis import diagnose_case
from app.services.planner import first_allowed
from simulator.cases import SyntheticRecoveryScenario, generate_recovery_cases
from simulator.customer_behaviour import CustomerBehaviour
from simulator.customers import generate_synthetic_population
from simulator.environment import RecoveryEnvironment
from simulator.evaluation import _merchant_profile, _source_context


MAX_STEPS = 4
# Short waits matter too: near a deadline there may be only hours left.
WAITS = (6, 12, 24, 48, 72, 96, 120, 168)
PERSON_WAITS = (96, 168, 336)
CONTACTS = MerchantPolicyEngine.CUSTOMER_CONTACT_ACTIONS


def generate_case_histories(
    *,
    cases: int,
    behaviour: CustomerBehaviour,
    seed: int,
    merchants: int = 40,
    customers_per_merchant: int = 250,
) -> pd.DataFrame:
    """One row per step. Rows with the same ``case_id`` are one history, in order."""
    population = generate_synthetic_population(
        merchant_count=merchants, customers_per_merchant=customers_per_merchant, seed=seed
    )
    batch = generate_recovery_cases(
        population, cases, seed=seed + 1, reference_time=population.reference_time
    )
    environment = RecoveryEnvironment(seed=seed + 2, behaviour=behaviour)
    merchants_by_id = {item.id: item for item in population.merchants}
    customers_by_id = {item.id: item for item in population.customers}

    rows: list[dict[str, Any]] = []
    for scenario in batch.scenarios:
        if scenario.case.customer_id is None:
            continue
        rows += _follow_case(
            scenario,
            merchants_by_id[scenario.case.merchant_id],
            customers_by_id[scenario.case.customer_id],
            environment,
            batch.reference_time,
            Random(f"{seed}|{scenario.case.id}"),
        )
    return pd.DataFrame(rows)


def _follow_case(
    scenario: SyntheticRecoveryScenario,
    merchant: Any,
    customer: Any,
    environment: RecoveryEnvironment,
    now: datetime,
    random: Random,
) -> list[dict[str, Any]]:
    engine = MerchantPolicyEngine()
    diagnosis = diagnose_case(scenario.case)
    case = scenario.case.model_copy(deep=True)
    history: list[RecoveryAction] = []
    contacts: list[datetime] = []
    rows: list[dict[str, Any]] = []

    for step in range(MAX_STEPS):
        tried = {action.action_type for action in history}
        context = PolicyContext(
            now=now, customer_do_not_contact=customer.do_not_contact, action_history=history
        )
        options = []
        for action in generate_candidate_actions(case, diagnosis).actions:
            if action.action_type in tried or action.action_type == RecoveryActionType.STOP:
                continue
            # Actions that need approval are kept, as if a person had said yes.
            first, final, execute_at = first_allowed(engine, case, action, merchant.policy, context)
            if final.decision not in {PolicyDecision.BLOCKED, PolicyDecision.DEFERRED}:
                options.append((action, first.decision, execute_at))
        if not options:
            break

        action, decision, execute_at = random.choice(options)
        person = action.action_type == RecoveryActionType.ESCALATE_TO_HUMAN
        wait = random.choice(PERSON_WAITS if person else WAITS)
        features = build_action_feature_row(
            recovery_case=case,
            customer=customer,
            diagnosis=diagnosis,
            action=action,
            merchant=_merchant_profile(merchant),
            source=_source_context(scenario),
            policy_decision=decision,
            eligible_action_count=len(options),
            selection_time=now,
            execute_at=execute_at,
        )
        result = environment.simulate_action(
            scenario.model_copy(update={"case": case}),
            merchant,
            customer,
            action.model_copy(update={"status": ActionStatus.APPROVED}),
            now=execute_at,
            contacts=contacts,
        )
        # A later payment doesn't count: by then the agent has moved on and
        # cancelled the link.
        paid = result.success and result.recovery_delay_hours <= wait
        rows.append(
            {
                **features,
                **describe_history(
                    failure_class=features["failure_class"],
                    action_type=features["action_type"],
                    contacts=contacts,
                    steps_tried=step,
                    execute_at=execute_at,
                    follow_up_hours=wait,
                ),
                "case_id": case.id,
                "merchant_id": case.merchant_id,
                "customer_id": customer.id,
                "step": step + 1,
                "behavior_selection_probability": 1 / len(options),
                "recovered": int(paid),
                "recovered_amount": float(result.recovered_amount_this_action) if paid else 0.0,
                # The simulator's own answer. For checking models, never for training.
                "latent_recovery_probability": result.latent_recovery_probability
                * environment.share_paid_within(customer.id, action.action_type, wait),
            }
        )
        if paid or person:
            break

        if action.action_type in CONTACTS:
            contacts.append(execute_at)
            case.previous_contacts += 1
            if environment.opts_out(scenario, action, contacts=contacts, now=execute_at):
                customer = customer.model_copy(update={"do_not_contact": True})
        if action.action_type in MerchantPolicyEngine.RETRY_ACTIONS:
            case.recovery_retry_count += 1
        history.append(
            action.model_copy(
                update={"status": ActionStatus.EXECUTED, "executed_at": execute_at}
            )
        )
        now = execute_at + timedelta(hours=wait)
    return rows
