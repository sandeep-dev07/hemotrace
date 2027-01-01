import asyncio

import httpx
import pytest
from pydantic import ValidationError

from hemotrace.main import create_app

FLAG = "HEMOTRACE_EXPERIMENTAL_SCREENING_ENABLED"


def request(app, method, path, **kwargs):
    async def send():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_health_reports_research_mode_and_screening_disabled_by_default(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    app = create_app()
    response = request(app, "GET", "/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "research_only": True,
        "experimental_screening_enabled": False,
    }
    assert request(app, "GET", "/openapi.json").status_code == 404


def test_true_flag_changes_health_without_enabling_screening_routes(monkeypatch):
    monkeypatch.setenv(FLAG, "true")
    app = create_app()
    assert request(app, "GET", "/health").json()["experimental_screening_enabled"] is True
    assert request(app, "POST", "/screening", json={}).status_code == 404


def test_invalid_flag_fails_at_startup(monkeypatch):
    monkeypatch.setenv(FLAG, "unknown")
    with pytest.raises(ValidationError):
        create_app()
