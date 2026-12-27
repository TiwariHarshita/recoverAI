from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session, sessionmaker

from app.config import MODEL_PATH, STEP_MODEL_PATH, AgentSettings
from app.db.database import session_scope
from app.db.repositories import (
    AuditEventRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from app.domain.action_scoring import ActionSelectionResult, SelectionOutcome
from app.domain.actions import RecoveryAction
from app.domain.audit import AuditEvent
from app.domain.customer import Customer
from app.domain.diagnosis import DiagnosisResult
from app.domain.enums import (
    ActionStatus,
    AuditActor,
    AuditEventType,
    CommunicationChannel,
    PolicyDecision,
    RecoveryActionType,
    RecoveryCaseStatus,
)
from app.domain.recovery_case import RecoveryCase
from app.integrations.razorpay import (
    RazorpayAuthenticationError,
    RazorpayConfigurationError,
    RazorpayIntegrationError,
)
from app.policy.merchant_policy_engine import MerchantPolicyEngine
from app.policy.models import PolicyContext
from app.services.action_executor import PAYMENT_LINK_ACTIONS, RecoveryActionExecutor
from app.services.action_selector import select_best_recovery_action
from app.services.candidate_actions import generate_candidate_actions
from app.services.diagnosis import apply_diagnosis
from app.services.planner import RecoveryPlanner
from app.services.recovery_context import RecoveryContextBuilder


logger = logging.getLogger(__name__)

CLOSED = {
    RecoveryCaseStatus.RECOVERED,
    RecoveryCaseStatus.STOPPED,
    RecoveryCaseStatus.ESCALATED,
}
NEW = {RecoveryCaseStatus.OPEN, RecoveryCaseStatus.DIAGNOSED}
INTERRUPTED_AFTER = timedelta(minutes=10)
AWAITING_PAYMENT = {RecoveryCaseStatus.ACTION_EXECUTED, RecoveryCaseStatus.WAITING_CUSTOMER}
ASKS_FOR_MONEY = PAYMENT_LINK_ACTIONS | {RecoveryActionType.DELAYED_RETRY}
STILL_PROCESSING_WAIT = timedelta(hours=1)
RETRIES = {RecoveryActionType.IMMEDIATE_RETRY, RecoveryActionType.DELAYED_RETRY}


class RecoveryConflictError(ValueError):
    """The case is not in a state that allows the requested change."""


@lru_cache(maxsize=1)
def load_default_model():
    from app.ml.catboost_model import CatBoostRecoveryModel

    return CatBoostRecoveryModel.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_step_model():
    from app.ml.step_chance import StepChanceModel

    return StepChanceModel.load(STEP_MODEL_PATH)


class RecoveryService:
    """The recovery agent.

    One step: check the stopping rules, diagnose, list actions, apply merchant
    policy, score what is allowed, then execute, schedule or ask for approval.
    ``run_due_cases`` comes back later to follow up, try something else, or stop.
    """

    def __init__(
        self,
        session: Session,
        *,
        settings: AgentSettings | None = None,
        razorpay_client: Any | None = None,
        probability_model: Any | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.session = session
        self.settings = settings or AgentSettings.from_env()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.cases = RecoveryCaseRepository(session)
        self.actions = RecoveryActionRepository(session)
        self.audit = AuditEventRepository(session)
        self.context = RecoveryContextBuilder(
            session, default_archetype=self.settings.merchant_archetype
        )
        self.policy_engine = MerchantPolicyEngine()
        self.executor = RecoveryActionExecutor(
            case_repository=self.cases,
            action_repository=self.actions,
            razorpay_client=razorpay_client,
            clock=self.clock,
            notify_customers=self.settings.notify_customers,
        )
        self._model = probability_model
        self._last_audit_at: datetime | None = None

    # ------------------------------------------------------------------
    # Entry points
    # ------------------------------------------------------------------

    def start(self, case_id: str) -> RecoveryCase:
        """Take the first step on a new case. Safe to call twice."""
        case = self._require(case_id, wait=True)
        if case.status not in NEW:
            return case
        return self._plan(case)

    def due_case_ids(self) -> list[str]:
        now = self.clock()
        return [
            case.id
            for case in self.cases.list_recent(limit=None)
            if case.status not in CLOSED and self._is_due(case, now)
        ]

    def step(self, case_id: str) -> bool:
        """Take the next step if it is due. False means there was nothing to do."""
        case = self.cases.lock(case_id)
        if case is None or case.status in CLOSED or not self._is_due(case, self.clock()):
            return False
        if self._must_review(case):
            self._hand_over_for_review(case)
        elif case.status == RecoveryCaseStatus.ACTION_SCHEDULED:
            self._release(case)
        elif case.status == RecoveryCaseStatus.PLANNED and self._selected(case):
            # The server stopped mid-step. Reuse the same action, because its id
            # is the link's reference_id and Razorpay will not accept it twice.
            self._run(case, self._selected(case), self.executor.execute)
        else:
            self._plan(case)
        return True

    def approve(self, case_id: str, *, approver: str) -> RecoveryCase:
        case, action = self._awaiting_approval(case_id)
        self._audit(
            case,
            AuditEventType.APPROVAL_RECEIVED,
            AuditActor.HUMAN,
            f"{approver} approved {_label(action)}.",
            {"action_id": action.id, "approved_by": approver, "approved": True},
        )
        action.metadata = {**action.metadata, "approved_by": approver}

        # Time has passed since this was planned, so the rules are checked again.
        decision = self._policy_check(case, action)
        if decision.decision == PolicyDecision.BLOCKED:
            return self._cancel_and_replan(case, action, decision.explanation)
        if decision.decision == PolicyDecision.DEFERRED:
            run_at = max(decision.eligible_at, action.scheduled_for or decision.eligible_at)
            return self._schedule(case, action, run_at, decision.explanation)
        action.status = ActionStatus.APPROVED
        return self._execute(case, action)

    def reject(self, case_id: str, *, approver: str, reason: str = "") -> RecoveryCase:
        case, action = self._awaiting_approval(case_id)
        action.status = ActionStatus.CANCELLED
        self.actions.save(action)
        self._audit(
            case,
            AuditEventType.APPROVAL_RECEIVED,
            AuditActor.HUMAN,
            f"{approver} rejected {_label(action)}."
            + (f" Reason: {reason}" if reason else ""),
            {"action_id": action.id, "approved_by": approver, "approved": False},
        )
        return self._stop(case, "A person rejected the proposed action.", AuditActor.HUMAN)

    def stop(self, case_id: str, *, actor: str, reason: str = "") -> RecoveryCase:
        case = self._require(case_id)
        if case.status in {RecoveryCaseStatus.RECOVERED, RecoveryCaseStatus.STOPPED}:
            raise RecoveryConflictError(f"The case is already {case.status.value}.")
        self._cancel_pending_action(case)
        return self._stop(
            case,
            f"{actor} stopped recovery." + (f" Reason: {reason}" if reason else ""),
            AuditActor.HUMAN,
        )

    # ------------------------------------------------------------------
    # Planning
    # ------------------------------------------------------------------

    def _plan(self, case: RecoveryCase) -> RecoveryCase:
        history = self.actions.list_for_case(case.id)
        reason = self._stopping_reason(case, history)
        if reason and not self._must_review(case):
            return self._close_out(case, reason)

        first_look = case.status == RecoveryCaseStatus.OPEN or not history
        diagnosis = apply_diagnosis(case)
        if first_look and not self._was_diagnosed(case):
            self._audit(
                case,
                AuditEventType.CASE_DIAGNOSED,
                AuditActor.SYSTEM,
                diagnosis.summary,
                {
                    "failure_class": diagnosis.failure_class.value,
                    "certainty": diagnosis.certainty.value,
                },
            )

        if self._must_review(case):
            return self._hand_over_for_review(case)

        customer = self.context.ensure_customer(case)
        tried = {action.action_type for action in history if self._counts_as_tried(action)}
        candidates = [
            action
            for action in generate_candidate_actions(case, diagnosis).actions
            if action.action_type not in tried
        ]
        for action in candidates:
            action.created_at = self.clock()

        try:
            result = self._decide(case, customer, diagnosis, candidates, history)
        except Exception as exc:  # A scoring fault must never drop the case.
            logger.exception("Could not score recovery case %s", case.id)
            self._audit(
                case,
                AuditEventType.ERROR,
                AuditActor.SYSTEM,
                "The agent could not score this case, so it was handed to a person.",
                {"error_type": type(exc).__name__},
            )
            return self._escalate(case, "Scoring failed.")

        self._record_decision(case, result)
        action = result.selected_action
        if action is None or result.outcome == SelectionOutcome.NO_ELIGIBLE_ACTION:
            return self._close_out(
                case,
                "Nothing new is left to try."
                if not candidates
                else "Merchant policy blocked every remaining action.",
            )

        if action.action_type == RecoveryActionType.DELAYED_RETRY:
            # Quiet hours may push the retry later, but never make it earlier.
            wait_until = self.clock() + timedelta(hours=self.settings.delayed_retry_hours)
            action.scheduled_for = max(wait_until, action.scheduled_for or wait_until)

        case.selected_action_id = action.id
        case.predicted_recovery_probability = action.predicted_recovery_probability
        case.expected_recovery_value = action.expected_recovery_value
        case.status = RecoveryCaseStatus.PLANNED
        self._save(case)
        self.actions.save(action)

        if result.outcome == SelectionOutcome.REQUIRE_APPROVAL:
            case.status = RecoveryCaseStatus.WAITING_APPROVAL
            self._save(case)
            self._audit(
                case,
                AuditEventType.APPROVAL_REQUESTED,
                AuditActor.POLICY_ENGINE,
                f"{_label(action)} needs a person's approval first.",
                {
                    "action_id": action.id,
                    "reason": result.selected_score.execution_policy_explanation
                    if result.selected_score
                    else None,
                },
            )
            return case
        if result.outcome == SelectionOutcome.SCHEDULE:
            explanation = (
                result.selected_score.policy_explanation_at_selection
                if result.selected_score
                else "Not allowed yet."
            )
            return self._schedule(case, action, action.scheduled_for, explanation)
        # Save the plan before calling Razorpay, so a crash can be resumed safely.
        # Saving releases the case, so take it back and see if anything changed.
        self.session.commit()
        case = self._require(case.id, wait=True)
        if case.status != RecoveryCaseStatus.PLANNED or case.selected_action_id != action.id:
            return case
        return self._execute(case, action)

    def _must_review(self, case: RecoveryCase) -> bool:
        return self._remaining(case) > 0 and self.policy_engine.needs_risk_review(case)

    def _hand_over_for_review(self, case: RecoveryCase) -> RecoveryCase:
        """Possible fraud always goes to a person, whatever the amount."""
        self._cancel_pending_action(case)
        self._record_rules(case, [], "A risk check failed, so the agent may not contact the customer.")
        action = RecoveryAction(
            case_id=case.id,
            action_type=RecoveryActionType.ESCALATE_TO_HUMAN,
            reason="A payment failed a risk check. Review it before contacting the customer.",
            created_at=self.clock(),
        )
        case.selected_action_id = action.id
        case.status = RecoveryCaseStatus.PLANNED
        self._save(case)
        self.actions.save(action)
        return self._run(case, action, self.executor.execute)

    def _decide(
        self,
        case: RecoveryCase,
        customer: Customer,
        diagnosis: DiagnosisResult,
        candidates: list[RecoveryAction],
        history: list[RecoveryAction],
    ) -> ActionSelectionResult:
        merchant = self.context.merchant_profile(case)
        policy = self.context.merchant_policy(case.merchant_id)
        context = self._policy_context(case, customer, history)
        source = self.context.source(case)
        if self.settings.decisions == "plan":
            planner = RecoveryPlanner(
                self._probability_model(),
                engine=self.policy_engine,
                max_steps=self.settings.max_steps_per_case,
            )
            return planner.plan(
                case=case,
                customer=customer,
                diagnosis=diagnosis,
                candidates=candidates,
                merchant=merchant,
                policy=policy,
                context=context,
                source=source,
            )
        return select_best_recovery_action(
            recovery_case=case,
            customer=customer,
            diagnosis=diagnosis,
            candidate_actions=candidates,
            merchant=merchant,
            merchant_policy=policy,
            policy_context=context,
            source_context=source,
            probability_model=self._probability_model(),
            policy_engine=self.policy_engine,
        )

    def _stopping_reason(
        self, case: RecoveryCase, history: list[RecoveryAction]
    ) -> str | None:
        """Hard limits, checked before every step."""
        if self._remaining(case) <= 0:
            return "Nothing is left to recover."
        if case.metadata.get("dispute_active"):
            return "The customer has an open dispute."
        if self.clock() >= self._deadline(case):
            return "The merchant's recovery window has ended."
        steps = sum(
            1
            for action in history
            if action.status == ActionStatus.EXECUTED
            and action.action_type != RecoveryActionType.WAIT
        )
        if steps >= self.settings.max_steps_per_case:
            return f"The limit of {self.settings.max_steps_per_case} recovery steps was reached."
        return None

    # ------------------------------------------------------------------
    # Acting
    # ------------------------------------------------------------------

    def _execute(self, case: RecoveryCase, action: RecoveryAction) -> RecoveryCase:
        if action.action_type == RecoveryActionType.DELAYED_RETRY:
            run_at = action.scheduled_for or self.clock() + timedelta(
                hours=self.settings.delayed_retry_hours
            )
            return self._schedule(case, action, run_at, "Giving the customer time first.")
        return self._run(case, action, self.executor.execute)

    def _release(self, case: RecoveryCase) -> RecoveryCase:
        action = self._selected(case)
        if action is None:
            return self._plan(case)
        reason = self._stopping_reason(case, self.actions.list_for_case(case.id))
        if reason:
            self._cancel_pending_action(case)
            return self._close_out(case, reason)

        decision = self._policy_check(case, action)
        if decision.decision == PolicyDecision.BLOCKED:
            return self._cancel_and_replan(case, action, decision.explanation)
        if decision.decision == PolicyDecision.DEFERRED:
            return self._schedule(case, action, decision.eligible_at, decision.explanation)
        if (
            decision.decision == PolicyDecision.REQUIRES_APPROVAL
            and not action.metadata.get("approved_by")
        ):
            action.status = ActionStatus.REQUIRES_APPROVAL
            self.actions.save(action)
            case.status = RecoveryCaseStatus.WAITING_APPROVAL
            self._save(case)
            self._audit(
                case,
                AuditEventType.APPROVAL_REQUESTED,
                AuditActor.POLICY_ENGINE,
                f"{_label(action)} needs a person's approval first.",
                {"action_id": action.id, "reason": decision.explanation},
            )
            return case
        return self._run(case, action, self.executor.execute_scheduled)

    def _run(self, case: RecoveryCase, action: RecoveryAction, execute: Callable) -> RecoveryCase:
        customer = self.context.ensure_customer(case)
        try:
            if action.action_type in ASKS_FOR_MONEY and not self._still_unpaid(case, action):
                return case
            # Only one link may be live, or the customer could pay twice.
            self._cancel_live_link(case, keep=action.id)
            action = execute(case, action, customer=customer)
        except RazorpayIntegrationError as exc:
            return self._execution_failed(case, action, exc)

        if action.action_type in RETRIES:
            case.recovery_retry_count += 1
        if action.channel != CommunicationChannel.NONE:
            case.previous_contacts += 1
        self._save(case)

        event = {
            RecoveryActionType.ESCALATE_TO_HUMAN: AuditEventType.CASE_ESCALATED,
            RecoveryActionType.STOP: AuditEventType.CASE_STOPPED,
        }.get(action.action_type, AuditEventType.ACTION_EXECUTED)
        self._audit(
            case,
            event,
            AuditActor.SYSTEM,
            f"Handed to a person. {action.reason or ''}".strip()
            if event == AuditEventType.CASE_ESCALATED
            else f"{_label(action)}: done.",
            {
                "action_id": action.id,
                "payment_link_id": action.metadata.get("razorpay_payment_link_id"),
                "message": action.metadata.get("message"),
                "original_payment": action.metadata.get("original_payment"),
            },
        )
        return case

    def _still_unpaid(self, case: RecoveryCase, action: RecoveryAction) -> bool:
        """Ask Razorpay about the original payment, which can succeed days after it failed.

        False means no link may be sent, and the case has already been updated.
        """
        if not case.payment_id:
            return True
        payment = self.executor.fetch_payment(case.payment_id)
        status = str(payment.get("status") or "unknown")
        if status == "failed":
            action.metadata = {**action.metadata, "original_payment": status}
            return True
        if status == "created":
            self._schedule(
                case,
                action,
                self.clock() + STILL_PROCESSING_WAIT,
                "Razorpay is still processing the original payment.",
            )
            return False

        self._cancel_pending_action(case)
        paid = Decimal(int(payment.get("amount") or 0)) / 100
        refunded = int(payment.get("amount_refunded") or 0) > 0
        # If they also paid part of it through our link, they have now paid too much.
        clean = not refunded and not case.recovered_amount and paid >= case.amount_at_risk
        if status == "captured" and clean:
            self._original_payment_succeeded(case)
        elif status == "authorized":
            self._escalate(
                case,
                "The bank approved the original payment after all. "
                "Collect or refund it in Razorpay.",
                original_payment=status,
            )
        else:
            self._escalate(
                case,
                f"Razorpay now shows the original payment as {status}. Check it.",
                original_payment=status,
            )
        return False

    def _original_payment_succeeded(self, case: RecoveryCase) -> None:
        self._cancel_link_quietly(case)
        case.recovered_amount = case.amount_at_risk
        case.status = RecoveryCaseStatus.RECOVERED
        case.closed_at = self.clock()
        self._save(case)
        data = {"recovered_amount": str(case.recovered_amount), "original_payment": "captured"}
        for event, message in (
            (AuditEventType.PAYMENT_RECEIVED, "The original payment went through after all."),
            (AuditEventType.CASE_RECOVERED, "The agent stopped asking for money."),
        ):
            self._audit(case, event, AuditActor.RAZORPAY, message, data)

    def _execution_failed(
        self, case: RecoveryCase, action: RecoveryAction, exc: RazorpayIntegrationError
    ) -> RecoveryCase:
        failures = int(action.metadata.get("failure_count", 0)) + 1
        action.metadata = {
            **action.metadata,
            "failure_count": failures,
            "execution_error": str(exc),
            "execution_error_type": type(exc).__name__,
        }
        # Trying again cannot fix missing or rejected API keys.
        permanent = isinstance(exc, (RazorpayConfigurationError, RazorpayAuthenticationError))
        give_up = permanent or failures >= self.settings.max_execution_failures
        action.status = ActionStatus.FAILED
        self.actions.save(action)
        self._audit(
            case,
            AuditEventType.ACTION_FAILED,
            AuditActor.RAZORPAY,
            f"{_label(action)} failed (attempt {failures}): {exc}",
            {"action_id": action.id, "error_type": type(exc).__name__, "attempt": failures},
        )
        if give_up:
            return self._escalate(case, "Razorpay calls kept failing, so no more were made.")

        # The action keeps its id, which is the link's reference_id. If the first
        # call did get through, Razorpay rejects the repeat instead of making two.
        delay = timedelta(minutes=self.settings.execution_retry_minutes * 2 ** (failures - 1))
        return self._schedule(case, action, self.clock() + delay, "Trying again after an error.")

    def _schedule(
        self, case: RecoveryCase, action: RecoveryAction, run_at: datetime | None, why: str
    ) -> RecoveryCase:
        run_at = run_at or self.clock() + timedelta(hours=self.settings.delayed_retry_hours)
        action.status = ActionStatus.SCHEDULED
        action.scheduled_for = run_at
        self.actions.save(action)
        case.status = RecoveryCaseStatus.ACTION_SCHEDULED
        self._save(case)
        self._audit(
            case,
            AuditEventType.ACTION_SELECTED,
            AuditActor.SYSTEM,
            f"{_label(action)} scheduled. {why}",
            {"action_id": action.id, "scheduled_for": run_at.isoformat()},
        )
        return case

    # ------------------------------------------------------------------
    # Finishing
    # ------------------------------------------------------------------

    def settle(self, case_id: str) -> RecoveryCase:
        """After full payment, make sure nothing else can be collected."""
        case = self._require(case_id, wait=True)
        if case.status == RecoveryCaseStatus.RECOVERED:
            self._cancel_pending_action(case)
            self._cancel_link_quietly(case)
        return case

    def _close_out(self, case: RecoveryCase, reason: str) -> RecoveryCase:
        self._cancel_pending_action(case)
        needs_a_person = bool(
            case.metadata.get("dispute_active")
        ) or self.policy_engine.needs_risk_review(case)
        if needs_a_person or self._remaining(case) >= self.settings.escalation_minimum:
            return self._escalate(case, reason)
        return self._stop(case, reason, AuditActor.SYSTEM)

    def _escalate(self, case: RecoveryCase, reason: str, **facts: str) -> RecoveryCase:
        self._cancel_link_quietly(case)
        case.status = RecoveryCaseStatus.ESCALATED
        self._save(case)
        self._audit(
            case,
            AuditEventType.CASE_ESCALATED,
            AuditActor.SYSTEM,
            f"Handed to a person. {reason}",
            {"reason": reason, "remaining": str(self._remaining(case)), **facts},
        )
        return case

    def _stop(self, case: RecoveryCase, reason: str, actor: AuditActor) -> RecoveryCase:
        self._cancel_link_quietly(case)
        case.status = RecoveryCaseStatus.STOPPED
        case.closed_at = self.clock()
        self._save(case)
        self._audit(
            case,
            AuditEventType.CASE_STOPPED,
            actor,
            f"Recovery stopped. {reason}",
            {"reason": reason, "remaining": str(self._remaining(case))},
        )
        return case

    def _cancel_live_link(self, case: RecoveryCase, *, keep: str | None = None) -> None:
        for action in self.actions.list_for_case(case.id):
            link_id = action.metadata.get("razorpay_payment_link_id")
            # The action being repeated keeps its link, because it is about to use it.
            if not link_id and action.metadata.get("link_unclear") and action.id != keep:
                self.executor.close_unclear_link(action)
                action.metadata = {
                    key: value for key, value in action.metadata.items() if key != "link_unclear"
                }
                self.actions.save(action)
                continue
            if not link_id or action.metadata.get("link_closed"):
                continue
            self.executor.cancel_payment_link(str(link_id))
            action.metadata = {**action.metadata, "link_closed": "cancelled"}
            self.actions.save(action)

    def _cancel_link_quietly(self, case: RecoveryCase) -> None:
        """Closing a case must succeed even if Razorpay is unreachable."""
        try:
            self._cancel_live_link(case)
        except RazorpayIntegrationError as exc:
            self._audit(
                case,
                AuditEventType.ERROR,
                AuditActor.RAZORPAY,
                "The last payment link could not be cancelled. Please check it by hand.",
                {"error_type": type(exc).__name__},
            )

    def _cancel_pending_action(self, case: RecoveryCase) -> None:
        action = self._selected(case)
        if action and action.status in {
            ActionStatus.PROPOSED,
            ActionStatus.REQUIRES_APPROVAL,
            ActionStatus.APPROVED,
            ActionStatus.SCHEDULED,
        }:
            action.status = ActionStatus.CANCELLED
            self.actions.save(action)

    def _cancel_and_replan(
        self, case: RecoveryCase, action: RecoveryAction, explanation: str
    ) -> RecoveryCase:
        action.status = ActionStatus.BLOCKED
        self.actions.save(action)
        self._audit(
            case,
            AuditEventType.POLICY_CHECKED,
            AuditActor.POLICY_ENGINE,
            f"{_label(action)} is no longer allowed. {explanation}",
            {"action_id": action.id},
        )
        return self._plan(case)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _is_due(self, case: RecoveryCase, now: datetime) -> bool:
        if case.status in NEW:
            return True
        if case.status == RecoveryCaseStatus.PLANNED:
            return case.updated_at + INTERRUPTED_AFTER <= now
        if self._must_review(case):
            return True  # Possible fraud should not wait for the next planned step.
        action = self._selected(case)
        if case.status == RecoveryCaseStatus.ACTION_SCHEDULED:
            return action is None or action.scheduled_for is None or action.scheduled_for <= now
        if case.status in AWAITING_PAYMENT:
            started = (action.executed_at if action else None) or case.updated_at
            waiting = action is not None and action.action_type == RecoveryActionType.WAIT
            hours = self.settings.wait_hours if waiting else self.settings.follow_up_hours
            if action is not None:  # A plan chooses its own waiting time.
                hours = action.metadata.get("follow_up_hours", hours)
            return started + timedelta(hours=hours) <= now
        if case.status == RecoveryCaseStatus.WAITING_APPROVAL:
            # An unanswered approval must not stay open for ever.
            return now >= self._deadline(case)
        return False

    def _deadline(self, case: RecoveryCase) -> datetime:
        policy = self.context.merchant_policy(case.merchant_id)
        return case.created_at + timedelta(days=policy.max_recovery_window_days)

    def _policy_context(
        self, case: RecoveryCase, customer: Customer, history: list[RecoveryAction]
    ) -> PolicyContext:
        return PolicyContext(
            now=self.clock(),
            customer_do_not_contact=customer.do_not_contact,
            dispute_active=bool(case.metadata.get("dispute_active")),
            action_history=history,
        )

    def _policy_check(self, case: RecoveryCase, action: RecoveryAction):
        customer = self.context.ensure_customer(case)
        return self.policy_engine.evaluate(
            case,
            action,
            self.context.merchant_policy(case.merchant_id),
            self._policy_context(case, customer, self.actions.list_for_case(case.id)),
        )

    def _probability_model(self):
        if self._model is None:
            planning = self.settings.decisions == "plan"
            self._model = load_step_model() if planning else load_default_model()
        return self._model

    def _record_rules(self, case: RecoveryCase, blocked: list[dict], message: str) -> None:
        checks = self.policy_engine.rule_checks(
            case,
            self.context.merchant_policy(case.merchant_id),
            self._policy_context(
                case, self.context.ensure_customer(case), self.actions.list_for_case(case.id)
            ),
        )
        self._audit(
            case,
            AuditEventType.POLICY_CHECKED,
            AuditActor.POLICY_ENGINE,
            message,
            {"blocked": blocked, "checks": checks},
        )

    def _record_decision(self, case: RecoveryCase, result: ActionSelectionResult) -> None:
        blocked = [
            {
                "action": item.action_type.value,
                "reason": item.policy_reason,
                "explanation": item.policy_explanation,
            }
            for item in result.excluded_actions
        ]
        self._record_rules(
            case,
            blocked,
            f"Merchant policy allowed {len(result.scored_actions)} and blocked {len(blocked)}.",
        )
        if not result.scored_actions:
            return
        self._audit(
            case,
            AuditEventType.ACTION_SCORED,
            AuditActor.ML_MODEL,
            result.explanation,
            {
                "ranked": [
                    {
                        "action": score.action_type.value,
                        "probability": round(score.predicted_recovery_probability, 4),
                        "expected_value": str(score.expected_recovery_value),
                        "cost": str(
                            score.direct_action_cost + score.friction_cost + score.delay_cost
                        ),
                        "policy": score.execution_policy_decision.value,
                    }
                    for score in result.scored_actions
                ],
                "plan": [step.model_dump(mode="json") for step in result.plan],
            },
        )

    @staticmethod
    def _counts_as_tried(action: RecoveryAction) -> bool:
        return action.status in {
            ActionStatus.EXECUTED,
            ActionStatus.FAILED,
            ActionStatus.BLOCKED,
            ActionStatus.CANCELLED,
        }

    @staticmethod
    def _remaining(case: RecoveryCase) -> Decimal:
        return case.amount_at_risk - case.recovered_amount

    def _was_diagnosed(self, case: RecoveryCase) -> bool:
        return any(
            event.event_type == AuditEventType.CASE_DIAGNOSED
            for event in self.audit.list_for_case(case.id)
        )

    def _selected(self, case: RecoveryCase) -> RecoveryAction | None:
        return self.actions.get(case.selected_action_id) if case.selected_action_id else None

    def _require(self, case_id: str, *, wait: bool = False) -> RecoveryCase:
        case = self.cases.lock(case_id, wait=wait)
        if case is None:
            raise LookupError(f"No available recovery case {case_id}.")
        return case

    def _awaiting_approval(self, case_id: str) -> tuple[RecoveryCase, RecoveryAction]:
        case = self._require(case_id)
        action = self._selected(case)
        if (
            case.status != RecoveryCaseStatus.WAITING_APPROVAL
            or action is None
            or action.status != ActionStatus.REQUIRES_APPROVAL
        ):
            raise RecoveryConflictError("This case is not waiting for approval.")
        return case, action

    def _save(self, case: RecoveryCase) -> None:
        case.updated_at = self.clock()
        self.cases.save(case)

    def _audit(
        self,
        case: RecoveryCase,
        event_type: AuditEventType,
        actor: AuditActor,
        message: str,
        data: dict[str, Any],
    ) -> None:
        # Keep events in order even when several share one clock reading.
        at = self.clock()
        if self._last_audit_at is not None and at <= self._last_audit_at:
            at = self._last_audit_at + timedelta(microseconds=1)
        self._last_audit_at = at
        self.audit.append(
            AuditEvent(
                id=f"audit_{uuid4().hex}",
                case_id=case.id,
                event_type=event_type,
                actor=actor,
                message=message,
                data=data,
                created_at=at,
            )
        )


def _label(action: RecoveryAction) -> str:
    return action.action_type.value.replace("_", " ").capitalize()


def run_due_cases(
    factory: sessionmaker[Session],
    make_service: Callable[[Session], RecoveryService] = RecoveryService,
) -> list[str]:
    """Move every due case, each in its own transaction so one fault stays contained."""
    with session_scope(factory) as session:
        due = make_service(session).due_case_ids()
    done: list[str] = []
    for case_id in due:
        try:
            with session_scope(factory) as session:
                if make_service(session).step(case_id):
                    done.append(case_id)
        except Exception:
            logger.exception("Could not move recovery case %s", case_id)
    return done
