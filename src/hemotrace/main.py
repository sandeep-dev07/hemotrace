"""Phase 01 API."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from hemotrace.config import experimental_screening_enabled


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    research_only: Literal[True] = True
    experimental_screening_enabled: bool


def create_app() -> FastAPI:
    screening_enabled = experimental_screening_enabled()
    api = FastAPI(
        title="HemoTrace",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @api.get("/health")
    def health() -> HealthResponse:
        return HealthResponse(experimental_screening_enabled=screening_enabled)

    return api


app = create_app()
