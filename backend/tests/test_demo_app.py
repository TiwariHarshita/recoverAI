"""Start the real app in demo mode and use it the way the dashboard does."""

from __future__ import annotations

import time
from threading import Thread

import httpx
import uvicorn
from fastapi.testclient import TestClient

from app.main import app


def test_demo_app_starts_and_moves_cases_forward(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECOVERAI_DEMO", "1")
    monkeypatch.chdir(tmp_path)  # The demo database is created in the current folder.
    try:
        with TestClient(app) as client:
            assert client.get("/health").json() == {"status": "ok"}
            assert "RecoverAI" in client.get("/").text

            assert client.post("/api/demo/advance", params={"hours": 48}).status_code == 200
            summary = client.get("/api/summary").json()
            assert summary["cases"] > 0
            assert float(summary["recovered_amount"]) > 0

            case = client.get("/api/cases").json()[0]
            detail = client.get(f"/api/cases/{case['id']}").json()
            assert detail["audit"]

            # The dashboard names these methods, so renaming one would break its tables.
            for tested in client.get("/api/results").json()["decisions"]["results"].values():
                assert {"one_step", "person_last_patient", "planner"} <= set(tested)
    finally:
        app.dependency_overrides.clear()
        if hasattr(app.state, "demo"):
            app.state.demo.engine.dispose()
            del app.state.demo


def test_demo_answers_many_requests_at_once(tmp_path, monkeypatch) -> None:
    """Uses a real server, because the old freeze depended on real request timing."""
    monkeypatch.setenv("RECOVERAI_DEMO", "1")
    monkeypatch.chdir(tmp_path)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="critical"))
    server_thread = Thread(target=server.run, daemon=True)
    answered: list[int] = []

    def ask(path: str) -> None:
        for _ in range(50):
            answered.append(httpx.get(f"{address}{path}", timeout=5).status_code)

    try:
        server_thread.start()
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        address = f"http://127.0.0.1:{port}"
        threads = [
            Thread(target=ask, args=(path,), daemon=True)
            for path in ("/api/summary", "/api/cases") * 3
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
        assert answered == [200] * 300
    finally:
        server.should_exit = True
        server.force_exit = True
        server_thread.join(timeout=5)
        app.dependency_overrides.clear()
        if hasattr(app.state, "demo"):
            app.state.demo.engine.dispose()
            del app.state.demo


def test_case_api_is_closed_without_a_key(monkeypatch) -> None:
    monkeypatch.delenv("RECOVERAI_DEMO", raising=False)
    monkeypatch.setenv("RECOVERAI_API_KEY", "test-only-key")

    with TestClient(app) as client:
        assert client.get("/api/cases").status_code == 401
        assert client.get("/api/cases", headers={"x-api-key": "wrong"}).status_code == 401


def test_demo_can_open_a_few_days_in(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECOVERAI_DEMO", "1")
    monkeypatch.setenv("RECOVERAI_DEMO_START_DAY", "3")
    monkeypatch.chdir(tmp_path)
    try:
        with TestClient(app) as client:
            assert client.get("/api/status").json()["clock"]["day"] == 3
            assert float(client.get("/api/summary").json()["recovered_amount"]) > 0
            opening = [client.get(path).json() for path in ("/api/summary", "/api/cases?limit=500")]

            for _ in range(2):  # Going back has to work more than once.
                client.post("/api/demo/advance?hours=72")
                assert client.get("/api/summary").json() != opening[0]
                assert client.post("/api/demo/reset").json()["day"] == 3
                again = [
                    client.get(path).json() for path in ("/api/summary", "/api/cases?limit=500")
                ]
                assert again == opening
    finally:
        app.dependency_overrides.clear()
        if hasattr(app.state, "demo"):
            app.state.demo.engine.dispose()
            del app.state.demo


def test_demo_has_a_real_case_for_every_story(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("RECOVERAI_DEMO", "1")
    monkeypatch.setenv("RECOVERAI_DEMO_START_DAY", "6")  # The same day as in render.yaml.
    monkeypatch.chdir(tmp_path)
    try:
        with TestClient(app) as client:
            stories = client.get("/api/status").json()["stories"]
            cases = {name: client.get(f"/api/cases/{id}").json() for name, id in stories.items()}
            types = {name: [event["type"] for event in case["audit"]] for name, case in cases.items()}

            assert cases["second_try"]["status"] == "recovered"
            assert types["second_try"].count("action_scored") > 1
            assert cases["approval"]["status"] == "waiting_approval"
            assert cases["outage"]["status"] == "recovered"
            assert "action_failed" in types["outage"]
            assert cases["do_not_contact"]["status"] == "stopped"
            assert "action_executed" not in types["do_not_contact"]

            checks = {
                name: {check["rule"]: check["result"] for check in event["data"]["checks"]}
                for name, case in cases.items()
                for event in case["audit"]
                if event["type"] == "policy_checked"
            }
            assert checks["approval"]["approval"] == "approval"
            assert checks["do_not_contact"]["do_not_contact"] == "blocked"
    finally:
        app.dependency_overrides.clear()
        if hasattr(app.state, "demo"):
            app.state.demo.engine.dispose()
            del app.state.demo


def test_browsers_check_for_a_new_dashboard() -> None:
    client = TestClient(app)
    for path in ("/", "/static/style.css", "/static/app.js"):
        first = client.get(path)
        assert first.headers["cache-control"] == "no-cache"
    again = client.get("/static/app.js", headers={"if-none-match": first.headers["etag"]})
    assert again.status_code == 304
