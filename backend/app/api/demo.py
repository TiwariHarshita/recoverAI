from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.api.deps import demo_world, require_access
from app.config import BATCH_RUN_PATH, DECISIONS_PATH, EVALUATION_PATH


router = APIRouter(prefix="/api", tags=["dashboard"])


@router.get("/status")
def status(request: Request) -> dict[str, Any]:
    demo = demo_world(request)
    return {
        "demo": demo is not None,
        "clock": demo.status() if demo else None,
        "stories": demo.stories if demo else {},
    }


@router.get("/results", dependencies=[Depends(require_access)])
def results() -> dict[str, Any]:
    """The saved simulation results shown on the dashboard."""
    return {
        name: json.loads(path.read_text()) if path.exists() else None
        for name, path in (
            ("policies", EVALUATION_PATH),
            ("agent", BATCH_RUN_PATH),
            ("decisions", DECISIONS_PATH),
        )
    }


async def _demo(request: Request) -> AsyncIterator[Any]:
    demo = demo_world(request)
    if demo is None:
        raise HTTPException(404, "Only available in demo mode.")
    async with demo.gate:
        demo.last_used = time.monotonic()
        yield demo


@router.post("/demo/advance")
def advance(
    demo: Any = Depends(_demo), hours: int = Query(default=24, ge=1, le=72)
) -> dict[str, Any]:
    demo.advance(hours)
    return demo.status()


@router.post("/demo/reset")
def reset(demo: Any = Depends(_demo)) -> dict[str, Any]:
    demo.restart()
    return demo.status()
