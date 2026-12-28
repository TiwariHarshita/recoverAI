from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app.api.cases import router as cases_router
from app.api.demo import router as demo_router
from app.api.webhooks import router as webhooks_router
from app.config import demo_mode, demo_start_day, public_url
from app.keep_awake import keep_awake


STATIC = Path(__file__).resolve().parent / "static"


class DashboardFiles(StaticFiles):
    """Makes browsers check for a new version, so an update shows straight away."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    pings = None
    if demo_mode():
        from app.api.deps import get_db_session
        from app.db.database import session_scope
        from demo.world import DemoWorld

        demo = DemoWorld(start_day=demo_start_day())
        demo.open()
        app.state.demo = demo

        async def demo_session():
            async with demo.gate:
                demo.last_used = time.monotonic()
                with session_scope(demo.factory) as session:
                    yield session

        app.dependency_overrides[get_db_session] = demo_session
        if url := public_url():
            pings = asyncio.create_task(keep_awake(demo, url))
    yield
    if pings:
        pings.cancel()
        with suppress(asyncio.CancelledError):
            await pings


app = FastAPI(title="RecoverAI", version="1.0.0", lifespan=lifespan)
app.include_router(webhooks_router)
app.include_router(cases_router)
app.include_router(demo_router)
app.mount("/static", DashboardFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
