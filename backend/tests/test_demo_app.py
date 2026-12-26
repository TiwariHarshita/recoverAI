"""Start the real app in demo mode and use it the way the dashboard does."""

from __future__ import annotations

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
    finally:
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
