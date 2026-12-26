from __future__ import annotations

import secrets
from collections.abc import Iterator
from typing import Any

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy.orm import Session

from app.config import api_key
from app.db.database import get_session_factory
from app.services.recovery_service import RecoveryService


def get_db_session() -> Iterator[Session]:
    session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def demo_world(request: Request) -> Any | None:
    return getattr(request.app.state, "demo", None)


def get_recovery_service(
    request: Request, session: Session = Depends(get_db_session)
) -> RecoveryService:
    demo = demo_world(request)
    return demo.service(session) if demo else RecoveryService(session)


def require_access(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    """Every case endpoint needs the key. Only the demo, with made-up data, is open."""
    if demo_world(request) is not None:
        return
    expected = api_key()
    if expected is None:
        raise HTTPException(503, "Set RECOVERAI_API_KEY to use this API.")
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong API key.")
