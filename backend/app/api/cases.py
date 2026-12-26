from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import demo_world, get_db_session, get_recovery_service, require_access
from app.db.repositories import (
    AuditEventRepository,
    CustomerRepository,
    MerchantPolicyRepository,
    RecoveryActionRepository,
    RecoveryCaseRepository,
)
from app.domain.actions import RecoveryAction
from app.domain.enums import RecoveryCaseStatus
from app.domain.recovery_case import RecoveryCase
from app.services.recovery_service import (
    RecoveryConflictError,
    RecoveryService,
    run_due_cases,
)


router = APIRouter(prefix="/api", tags=["cases"], dependencies=[Depends(require_access)])


class ApprovalRequest(BaseModel):
    approver: str = Field(min_length=1, max_length=80)
    reason: str = Field(default="", max_length=300)


def _mask(value: str | None) -> str | None:
    if not value:
        return None
    if "@" in value:
        name, domain = value.split("@", 1)
        return f"{name[:1]}***@{domain}"
    return f"******{value[-4:]}"


def _case(case: RecoveryCase) -> dict[str, Any]:
    return {
        "id": case.id,
        "merchant_id": case.merchant_id,
        "customer_id": case.customer_id,
        "case_type": case.case_type.value,
        "status": case.status.value,
        "failure_class": case.failure_class.value,
        "payment_method": case.payment_method.value if case.payment_method else None,
        "amount_at_risk": str(case.amount_at_risk),
        "recovered_amount": str(case.recovered_amount),
        "currency": case.currency,
        "created_at": case.created_at,
        "updated_at": case.updated_at,
    }


def _action(action: RecoveryAction) -> dict[str, Any]:
    return {
        "id": action.id,
        "action_type": action.action_type.value,
        "channel": action.channel.value,
        "status": action.status.value,
        "reason": action.reason,
        "probability": action.predicted_recovery_probability,
        "expected_value": (
            str(action.expected_recovery_value)
            if action.expected_recovery_value is not None
            else None
        ),
        "scheduled_for": action.scheduled_for,
        "executed_at": action.executed_at,
        "message": action.metadata.get("message"),
        "payment_link": action.metadata.get("razorpay_payment_link_short_url"),
        "customer_notified": bool(action.metadata.get("customer_notified")),
    }


@router.get("/summary")
def summary(session: Session = Depends(get_db_session)) -> dict[str, Any]:
    cases = RecoveryCaseRepository(session).list_recent(limit=None)
    totals: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    for case in cases:
        for key, table in ((case.status.value, totals), (case.failure_class.value, failures)):
            row = table.setdefault(
                key, {"cases": 0, "at_risk": Decimal("0"), "recovered": Decimal("0")}
            )
            row["cases"] += 1
            row["at_risk"] += case.amount_at_risk
            row["recovered"] += case.recovered_amount
    at_risk = sum((case.amount_at_risk for case in cases), Decimal("0"))
    recovered = sum((case.recovered_amount for case in cases), Decimal("0"))
    return {
        "cases": len(cases),
        "amount_at_risk": str(at_risk),
        "recovered_amount": str(recovered),
        "recovery_rate": round(float(recovered / at_risk), 4) if at_risk else 0.0,
        "by_status": {key: _strings(row) for key, row in totals.items()},
        "by_failure": {key: _strings(row) for key, row in failures.items()},
    }


def _strings(row: dict[str, Any]) -> dict[str, Any]:
    return {key: str(value) if isinstance(value, Decimal) else value for key, value in row.items()}


@router.get("/cases")
def list_cases(
    status: RecoveryCaseStatus | None = None,
    limit: int = Query(default=100, ge=1, le=500),
    session: Session = Depends(get_db_session),
) -> list[dict[str, Any]]:
    cases = RecoveryCaseRepository(session).list_recent(status=status, limit=limit)
    return [_case(case) for case in cases]


@router.get("/cases/{case_id}")
def get_case(case_id: str, session: Session = Depends(get_db_session)) -> dict[str, Any]:
    case = RecoveryCaseRepository(session).get(case_id)
    if case is None:
        raise HTTPException(404, "Case not found.")
    customer = CustomerRepository(session).get(case.customer_id) if case.customer_id else None
    policy = MerchantPolicyRepository(session).get(case.merchant_id)
    return {
        **_case(case),
        "error": {
            "code": case.error_code,
            "reason": case.error_reason,
            "step": case.error_step,
            "source": case.error_source,
            "description": case.error_description,
        },
        "customer": {
            "email": _mask(customer.email),
            "phone": _mask(customer.phone),
            "success_rate": customer.historical_payment_success_rate,
            "do_not_contact": customer.do_not_contact,
        }
        if customer
        else None,
        "approval_threshold": str(policy.human_approval_threshold) if policy else None,
        "actions": [_action(item) for item in RecoveryActionRepository(session).list_for_case(case_id)],
        "audit": [
            {
                "type": event.event_type.value,
                "actor": event.actor.value,
                "message": event.message,
                "data": event.data,
                "at": event.created_at,
            }
            for event in AuditEventRepository(session).list_for_case(case_id)
        ],
    }


def _change(change, *args, **kwargs) -> dict[str, Any]:
    try:
        return _case(change(*args, **kwargs))
    except LookupError as exc:
        raise HTTPException(404, "Case not found, or another worker is using it.") from exc
    except RecoveryConflictError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/cases/{case_id}/approve")
def approve(
    case_id: str,
    body: ApprovalRequest,
    service: RecoveryService = Depends(get_recovery_service),
) -> dict[str, Any]:
    return _change(service.approve, case_id, approver=body.approver)


@router.post("/cases/{case_id}/reject")
def reject(
    case_id: str,
    body: ApprovalRequest,
    service: RecoveryService = Depends(get_recovery_service),
) -> dict[str, Any]:
    return _change(service.reject, case_id, approver=body.approver, reason=body.reason)


@router.post("/cases/{case_id}/stop")
def stop(
    case_id: str,
    body: ApprovalRequest,
    service: RecoveryService = Depends(get_recovery_service),
) -> dict[str, Any]:
    return _change(service.stop, case_id, actor=body.approver, reason=body.reason)


@router.post("/run-due")
def run_due(request: Request, session: Session = Depends(get_db_session)) -> dict[str, Any]:
    """Follow up on every case that is due. ``app.worker`` does this on a timer."""
    demo = demo_world(request)
    if demo:
        raise HTTPException(409, "The demo has its own clock. Use /api/demo/advance.")
    factory = sessionmaker(bind=session.get_bind(), autoflush=False, expire_on_commit=False)
    touched = run_due_cases(factory)
    return {"processed": len(touched), "case_ids": touched}
