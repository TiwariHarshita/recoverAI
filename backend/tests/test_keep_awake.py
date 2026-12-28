from __future__ import annotations

import asyncio
import time
from contextlib import suppress

import httpx
from fastapi.testclient import TestClient

from app import keep_awake as module
from app import main
from app.main import app


class FakeDemo:
    def __init__(self, last_used: float | None) -> None:
        self.gate = asyncio.Lock()
        self.last_used = last_used
        self.restarts = 0

    def restart(self) -> None:
        self.restarts += 1


def test_demo_resets_once_after_visitors_leave() -> None:
    async def check() -> None:
        unused = FakeDemo(None)
        assert not await module.reset_if_idle(unused)

        busy = FakeDemo(time.monotonic())
        assert not await module.reset_if_idle(busy)

        left = FakeDemo(time.monotonic() - module.IDLE_SECONDS - 1)
        assert await module.reset_if_idle(left)
        assert not await module.reset_if_idle(left)
        assert (unused.restarts, busy.restarts, left.restarts) == (0, 0, 1)

    asyncio.run(check())


def test_pings_continue_after_a_failure(monkeypatch) -> None:
    asked: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        if len(asked) == 1:
            raise httpx.ConnectError("down")
        return httpx.Response(502 if len(asked) == 2 else 200)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(answer), **kwargs),
    )

    async def check() -> None:
        task = asyncio.create_task(
            module.keep_awake(FakeDemo(None), "https://demo.example/", every=0.001)
        )
        async with asyncio.timeout(5):
            while len(asked) < 3:
                await asyncio.sleep(0.001)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    asyncio.run(check())
    assert set(asked) == {"https://demo.example/health"}


def test_only_the_hosted_demo_pings_and_visits_are_noticed(tmp_path, monkeypatch) -> None:
    started: list[str] = []

    async def record(demo, url) -> None:
        started.append(url)

    monkeypatch.setattr(main, "keep_awake", record)
    monkeypatch.setenv("RECOVERAI_DEMO", "1")
    monkeypatch.chdir(tmp_path)
    try:
        for url in ("", "https://demo.example"):
            monkeypatch.setenv("RENDER_EXTERNAL_URL", url)
            with TestClient(app) as client:
                demo = app.state.demo
                client.get("/health")
                assert demo.last_used is None  # Our own pings are not visitors.
                client.get("/api/summary")
                assert demo.last_used is not None
            demo.engine.dispose()
        assert started == ["https://demo.example"]
    finally:
        app.dependency_overrides.clear()
        if hasattr(app.state, "demo"):
            del app.state.demo
