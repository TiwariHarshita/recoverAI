from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.cases import router as cases_router
from app.api.demo import router as demo_router
from app.api.webhooks import router as webhooks_router
from app.config import demo_mode, demo_start_day


STATIC = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if demo_mode():
        from app.api.deps import get_db_session
        from app.db.database import session_scope
        from demo.world import DemoWorld

        demo = DemoWorld(start_day=demo_start_day())
        demo.advance(24 * demo.start_day)
        app.state.demo = demo

        async def demo_session():
            async with demo.gate:
                with session_scope(demo.factory) as session:
                    yield session

        app.dependency_overrides[get_db_session] = demo_session
    yield


app = FastAPI(title="RecoverAI", version="1.0.0", lifespan=lifespan)
app.include_router(webhooks_router)
app.include_router(cases_router)
app.include_router(demo_router)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
