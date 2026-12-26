from __future__ import annotations

import logging
from collections.abc import Callable

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_db_session
from app.db.database import session_scope
from app.integrations.razorpay_webhooks import (
    RazorpayWebhookConfigurationError,
    RazorpayWebhookPayloadError,
    RazorpayWebhookSignatureError,
)
from app.services.recovery_service import RecoveryService
from app.services.webhook_processor import RazorpayWebhookProcessor


logger = logging.getLogger(__name__)
router = APIRouter(tags=["webhooks"])


def run_agent(factory: sessionmaker[Session], case_id: str) -> None:
    """Runs after Razorpay has its answer, so a slow step never causes a resend."""
    try:
        with session_scope(factory) as session:
            service = RecoveryService(session)
            service.start(case_id)
            service.settle(case_id)
    except Exception:
        # The case is already saved, and run_due picks up anything unfinished.
        logger.exception("The agent could not process case %s", case_id)


def get_agent_runner() -> Callable[[sessionmaker[Session], str], None]:
    return run_agent


@router.post("/webhooks/razorpay")
async def razorpay_webhook(
    request: Request,
    background: BackgroundTasks,
    session: Session = Depends(get_db_session),
    agent_runner: Callable = Depends(get_agent_runner),
) -> dict[str, object]:
    raw_body = await request.body()
    try:
        result = RazorpayWebhookProcessor(session).process(
            raw_body,
            signature=request.headers.get("x-razorpay-signature"),
            razorpay_event_id=request.headers.get("x-razorpay-event-id"),
        )
    except (RazorpayWebhookSignatureError, RazorpayWebhookPayloadError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RazorpayWebhookConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    # Save the event before the agent opens its own transaction.
    session.commit()
    if result.case_id and not result.duplicate:
        factory = sessionmaker(bind=session.get_bind(), autoflush=False, expire_on_commit=False)
        background.add_task(agent_runner, factory, result.case_id)

    return {
        "ok": True,
        "event_id": result.event_id,
        "event_type": result.event_type,
        "status": result.status,
        "duplicate": result.duplicate,
        "case_id": result.case_id,
    }
