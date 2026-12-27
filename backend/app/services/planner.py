"""Plan several recovery steps ahead, then take only the first one.

For every order of steps the merchant's policy allows, and several waiting times
between them, this works out the money expected from the whole sequence:

    value(step) = chance x amount - cost + (1 - chance) x value(best next step)

It is a finite-horizon Markov decision process solved exactly by dynamic
programming. There are few enough steps to check every plan, so nothing is
approximated except the chances, which come from the trained model. After each
real result the agent plans again.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Protocol

import numpy as np
import pandas as pd

from app.domain.action_scoring import (
    ActionScore,
    ActionSelectionResult,
    ExcludedAction,
    MerchantScoringProfile,
    PlannedStep,
    RecoveryEconomicsConfig,
    RecoverySourceContext,
    SelectionOutcome,
)
from app.domain.actions import RecoveryAction
from app.domain.customer import Customer
from app.domain.diagnosis import DiagnosisResult
from app.domain.enums import ActionStatus, PolicyDecision, RecoveryActionType
from app.domain.policies import MerchantPolicy
from app.domain.recovery_case import RecoveryCase
from app.ml.inference_features import build_action_feature_row
from app.ml.step_chance import describe_history
from app.policy import MerchantPolicyEngine, PolicyContext
from app.policy.models import PolicyEvaluation
from app.services.action_selector import DEFAULT_RECOVERY_ECONOMICS


# Waiting times to compare between steps.
WAITS = (24, 48, 96, 168)
LONGEST_WAIT = 168
# The window limits when we act, not when a customer may pay. A last link stays
# open at least this long, even if the window ends first. Nothing new is sent.
LAST_STEP_WAIT = 96
PERSON_WAIT = 336
LOOK_AHEAD = 3
DELAYED_RETRY_HOURS = 24

PERSON = RecoveryActionType.ESCALATE_TO_HUMAN
WAIT = RecoveryActionType.WAIT
CONTACTS = MerchantPolicyEngine.CUSTOMER_CONTACT_ACTIONS
RETRIES = MerchantPolicyEngine.RETRY_ACTIONS


class StepModel(Protocol):
    def predict(self, rows: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class _State:
    """Where the case would stand after some imagined steps."""

    now: datetime
    history: tuple[RecoveryAction, ...]
    contacts: tuple[datetime, ...]
    steps_taken: int  # Waiting is not counted, the same as the agent's own limit.
    previous_contacts: int
    retries: int


@dataclass
class _Option:
    """One action with one waiting time, and what could follow if it fails."""

    action: RecoveryAction
    first_check: PolicyEvaluation
    final_check: PolicyEvaluation
    execute_at: datetime
    wait_hours: float
    row: int
    after: list[_Option] = field(default_factory=list)
    chance: float = 0.0
    cost: float = 0.0
    value: float = 0.0
    best_next: _Option | None = None


def first_allowed(
    engine: MerchantPolicyEngine,
    case: RecoveryCase,
    action: RecoveryAction,
    policy: MerchantPolicy,
    context: PolicyContext,
) -> tuple[PolicyEvaluation, PolicyEvaluation, datetime]:
    """Policy's answer now, its answer when the action could run, and that time."""
    now = context.now
    if action.action_type == RecoveryActionType.DELAYED_RETRY:
        now += timedelta(hours=DELAYED_RETRY_HOURS)
        context = context.model_copy(update={"now": now})
    first = engine.evaluate(case, action, policy, context)
    if first.decision != PolicyDecision.DEFERRED:
        return first, first, now
    later = context.model_copy(update={"now": first.eligible_at})
    return first, engine.evaluate(case, action, policy, later), first.eligible_at


class RecoveryPlanner:
    def __init__(
        self,
        model: StepModel,
        *,
        engine: MerchantPolicyEngine | None = None,
        economics: RecoveryEconomicsConfig = DEFAULT_RECOVERY_ECONOMICS,
        max_steps: int = 3,
    ) -> None:
        self.model = model
        self.engine = engine or MerchantPolicyEngine()
        self.economics = economics
        self.max_steps = max_steps

    def plan(
        self,
        *,
        case: RecoveryCase,
        customer: Customer,
        diagnosis: DiagnosisResult,
        candidates: Sequence[RecoveryAction],
        merchant: MerchantScoringProfile,
        policy: MerchantPolicy,
        context: PolicyContext,
        source: RecoverySourceContext,
    ) -> ActionSelectionResult:
        search = _Search(self, case, customer, policy, context, list(candidates))
        options, blocked = search.first_step()
        if not options:
            return ActionSelectionResult(
                case_id=case.id,
                outcome=SelectionOutcome.NO_ELIGIBLE_ACTION,
                excluded_actions=blocked,
                explanation="Merchant policy blocked every remaining action.",
            )

        rows = search.feature_rows(diagnosis, merchant, source)
        chances = np.asarray(self.model.predict(rows), dtype=float)
        if len(chances) != len(rows) or not np.all((chances >= 0) & (chances <= 1)):
            raise ValueError("The step model returned invalid chances.")
        amount = float(case.amount_at_risk - case.recovered_amount)
        for option in options:
            self._value(option, chances, amount, context.now)

        # Keep the best plan that begins with each action.
        best: dict[RecoveryActionType, _Option] = {}
        for option in options:
            kept = best.get(option.action.action_type)
            if kept is None or option.value > kept.value:
                best[option.action.action_type] = option
        ranked = sorted(best.values(), key=lambda item: -item.value)
        return self._result(case, ranked, blocked, amount)

    def _value(
        self, option: _Option, chances: np.ndarray, amount: float, start: datetime
    ) -> float:
        rule = self.economics.action_rules[option.action.action_type]
        delay = max(0.0, (option.execute_at - start).total_seconds() / 3600)
        option.chance = float(chances[option.row])
        option.cost = float(rule.direct_cost) + amount * (
            float(rule.friction_rate) + float(self.economics.delay_penalty_rate_per_hour) * delay
        )
        next_value = 0.0
        for following in option.after:
            value = self._value(following, chances, amount, start)
            if value > next_value:  # Below zero, stopping is better than going on.
                next_value, option.best_next = value, following
        option.value = (
            option.chance * amount * float(rule.expected_recovery_fraction)
            - option.cost
            + (1 - option.chance) * next_value
        )
        return option.value

    def _result(
        self,
        case: RecoveryCase,
        ranked: list[_Option],
        blocked: list[ExcludedAction],
        amount: float,
    ) -> ActionSelectionResult:
        chosen = ranked[0]
        steps = _steps(chosen)
        scores = [self._score(rank, item, amount) for rank, item in enumerate(ranked, start=1)]
        names = ", then ".join(step.action.value.replace("_", " ") for step in steps)
        explanation = f"Best plan: {names}. {_overall(steps):.0%} chance of a payment overall."

        action = chosen.action.model_copy(deep=True)
        action.predicted_recovery_probability = chosen.chance
        action.expected_recovery_value = _money(chosen.value)
        action.metadata = {**action.metadata, "follow_up_hours": chosen.wait_hours}
        deferred = chosen.first_check.decision == PolicyDecision.DEFERRED
        if deferred or action.action_type == RecoveryActionType.DELAYED_RETRY:
            action.scheduled_for = chosen.execute_at
        outcome = SelectionOutcome.EXECUTE
        if chosen.final_check.decision == PolicyDecision.REQUIRES_APPROVAL:
            outcome = SelectionOutcome.REQUIRE_APPROVAL
            action.status = ActionStatus.REQUIRES_APPROVAL
        elif deferred:
            outcome = SelectionOutcome.SCHEDULE
            action.status = ActionStatus.SCHEDULED
        return ActionSelectionResult(
            case_id=case.id,
            outcome=outcome,
            selected_action=action,
            selected_score=scores[0],
            scored_actions=scores,
            excluded_actions=blocked,
            plan=steps,
            explanation=explanation,
        )

    def _score(self, rank: int, item: _Option, amount: float) -> ActionScore:
        rule = self.economics.action_rules[item.action.action_type]
        recoverable = amount * float(rule.expected_recovery_fraction)
        friction = amount * float(rule.friction_rate)
        direct = float(rule.direct_cost)
        return ActionScore(
            rank=rank,
            action_id=item.action.id,
            action_type=item.action.action_type,
            policy_decision_at_selection=item.first_check.decision,
            policy_reason_at_selection=item.first_check.reason.value,
            policy_explanation_at_selection=item.first_check.explanation,
            execution_policy_decision=item.final_check.decision,
            execution_policy_reason=item.final_check.reason.value,
            execution_policy_explanation=item.final_check.explanation,
            eligible_at=item.first_check.eligible_at,
            predicted_recovery_probability=item.chance,
            recoverable_amount=_money(recoverable),
            expected_gross_recovery=_money(item.chance * recoverable),
            direct_action_cost=_money(direct),
            friction_cost=_money(friction),
            delay_cost=_money(max(0.0, item.cost - direct - friction)),
            # The whole plan that starts with this action, not this action alone.
            expected_recovery_value=_money(item.value),
            explanation="Value of the best plan that starts with this action.",
        )


class _Search:
    """Lists every allowed plan and the model rows needed to value them."""

    def __init__(
        self,
        planner: RecoveryPlanner,
        case: RecoveryCase,
        customer: Customer,
        policy: MerchantPolicy,
        context: PolicyContext,
        candidates: list[RecoveryAction],
    ) -> None:
        self.engine = planner.engine
        self.max_steps = planner.max_steps
        self.case, self.customer, self.policy, self.context = case, customer, policy, context
        self.candidates = [
            item for item in candidates if item.action_type != RecoveryActionType.STOP
        ]
        self.deadline = case.created_at + timedelta(days=policy.max_recovery_window_days)
        done = [item for item in context.action_history if item.status == ActionStatus.EXECUTED]
        self.start = _State(
            now=context.now,
            history=tuple(context.action_history),
            contacts=tuple(
                item.executed_at
                for item in done
                if item.action_type in CONTACTS and item.executed_at
            ),
            steps_taken=sum(item.action_type != WAIT for item in done),
            previous_contacts=case.previous_contacts,
            retries=case.recovery_retry_count,
        )
        self.already_done = len(done)
        self.rows: dict[tuple, int] = {}
        self.row_facts: list[tuple[RecoveryAction, _State, datetime, float, int]] = []

    def first_step(self) -> tuple[list[_Option], list[ExcludedAction]]:
        blocked: list[ExcludedAction] = []
        return self._options(self.start, self.candidates, 1, blocked), blocked

    def _options(
        self,
        state: _State,
        candidates: list[RecoveryAction],
        depth: int,
        blocked: list[ExcludedAction] | None = None,
    ) -> list[_Option]:
        case = self.case
        context = self.context
        if depth > 1:
            case = case.model_copy(
                update={
                    "previous_contacts": state.previous_contacts,
                    "recovery_retry_count": state.retries,
                }
            )
            context = context.model_copy(
                update={"now": state.now, "action_history": list(state.history)}
            )
        options: list[_Option] = []
        for action in candidates:
            first, final, execute_at = first_allowed(
                self.engine, case, action, self.policy, context
            )
            if final.decision in {PolicyDecision.BLOCKED, PolicyDecision.DEFERRED}:
                if blocked is not None:
                    blocked.append(
                        ExcludedAction(
                            action_id=action.id,
                            action_type=action.action_type,
                            policy_decision=final.decision,
                            policy_reason=final.reason.value,
                            policy_explanation=final.explanation,
                        )
                    )
                continue
            rest = [item for item in candidates if item is not action]
            options += self._waits(state, action, first, final, execute_at, rest, depth)
        return options

    def _waits(
        self,
        state: _State,
        action: RecoveryAction,
        first: PolicyEvaluation,
        final: PolicyEvaluation,
        execute_at: datetime,
        rest: list[RecoveryAction],
        depth: int,
    ) -> list[_Option]:
        def option(wait: float, after: list[_Option]) -> _Option:
            row = self._row(action, state, execute_at, wait, depth)
            return _Option(action, first, final, execute_at, wait, row, after)

        if action.action_type == PERSON:
            return [option(PERSON_WAIT, [])]  # The case is theirs from here.

        left = (self.deadline - execute_at).total_seconds() / 3600
        taken = state.steps_taken + (action.action_type != WAIT)
        options = []
        if depth < LOOK_AHEAD and taken < self.max_steps and rest:
            for wait in WAITS:
                if wait >= left:
                    break
                following = self._options(
                    self._after(state, action, execute_at, wait, taken), rest, depth + 1
                )
                if following:
                    options.append(option(wait, following))
        # Or make this the last step.
        options.append(option(min(LONGEST_WAIT, max(LAST_STEP_WAIT, left)), []))
        return options

    def _after(
        self,
        state: _State,
        action: RecoveryAction,
        execute_at: datetime,
        wait: float,
        taken: int,
    ) -> _State:
        contact = action.action_type in CONTACTS
        done = action.model_copy(
            update={"status": ActionStatus.EXECUTED, "executed_at": execute_at}
        )
        return replace(
            state,
            now=execute_at + timedelta(hours=wait),
            history=(*state.history, done),
            contacts=(*state.contacts, execute_at) if contact else state.contacts,
            steps_taken=taken,
            previous_contacts=state.previous_contacts + contact,
            retries=state.retries + (action.action_type in RETRIES),
        )

    def _row(
        self, action: RecoveryAction, state: _State, execute_at: datetime, wait: float, depth: int
    ) -> int:
        """Different plans often share a situation. The model is asked about each one once."""
        last_contact = max(state.contacts, default=None)
        steps_tried = self.already_done + depth - 1
        key = (
            action.action_type,
            execute_at,
            wait,
            last_contact,
            state.previous_contacts,
            state.retries,
            steps_tried,
        )
        if key not in self.rows:
            self.rows[key] = len(self.row_facts)
            self.row_facts.append((action, state, execute_at, wait, steps_tried))
        return self.rows[key]

    def feature_rows(
        self,
        diagnosis: DiagnosisResult,
        merchant: MerchantScoringProfile,
        source: RecoverySourceContext,
    ) -> pd.DataFrame:
        base: dict[RecoveryActionType, dict[str, object]] = {}
        rows = []
        for action, state, execute_at, wait, steps_tried in self.row_facts:
            if action.action_type not in base:
                base[action.action_type] = build_action_feature_row(
                    recovery_case=self.case,
                    customer=self.customer,
                    diagnosis=diagnosis,
                    action=action,
                    merchant=merchant,
                    source=source,
                    policy_decision=PolicyDecision.ALLOWED,
                    eligible_action_count=1,
                    selection_time=self.context.now,
                    execute_at=self.context.now,
                )
            fixed = base[action.action_type]
            hours_ahead = (execute_at - self.context.now).total_seconds() / 3600
            rows.append(
                {
                    **fixed,
                    "previous_contacts": state.previous_contacts,
                    "recovery_retry_count": state.retries,
                    "case_age_hours": fixed["case_age_hours"] + hours_ahead,
                    "customer_tenure_days": fixed["customer_tenure_days"] + hours_ahead / 24,
                    **describe_history(
                        failure_class=fixed["failure_class"],
                        action_type=fixed["action_type"],
                        contacts=state.contacts,
                        steps_tried=steps_tried,
                        execute_at=execute_at,
                        follow_up_hours=wait,
                    ),
                }
            )
        return pd.DataFrame(rows)


def _steps(option: _Option | None) -> list[PlannedStep]:
    steps = []
    while option is not None:
        steps.append(
            PlannedStep(
                action=option.action.action_type,
                run_at=option.execute_at,
                follow_up_hours=option.wait_hours,
                chance=option.chance,
            )
        )
        option = option.best_next
    return steps


def _overall(steps: list[PlannedStep]) -> float:
    return 1 - float(np.prod([1 - step.chance for step in steps]))


def _money(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"))
