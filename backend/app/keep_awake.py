"""Keep the hosted demo awake, and tidy it up after each visitor.

Render's free plan stops an app after 15 minutes without visitors, and starting it
again takes minutes. Visiting our own public address counts as a visitor.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx


logger = logging.getLogger(__name__)

PING_SECONDS = 10 * 60
IDLE_SECONDS = 30 * 60


async def keep_awake(demo: Any, url: str, *, every: float = PING_SECONDS) -> None:
    async with httpx.AsyncClient(timeout=30) as client:
        while True:
            await asyncio.sleep(every)
            try:
                (await client.get(f"{url.rstrip('/')}/health")).raise_for_status()
            except httpx.HTTPError as error:
                logger.warning("Keep-awake ping failed: %r", error)
            try:
                await reset_if_idle(demo)
            except Exception:  # One bad reset must not stop the pings.
                logger.exception("Could not reset the idle demo")


async def reset_if_idle(demo: Any, *, idle: float = IDLE_SECONDS) -> bool:
    """An app that never sleeps never starts afresh, so do it once visitors have left."""
    async with demo.gate:
        if demo.last_used is None or time.monotonic() - demo.last_used < idle:
            return False
        await asyncio.to_thread(demo.restart)
        demo.last_used = None
        return True
