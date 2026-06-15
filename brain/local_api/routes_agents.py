"""Agent import / detection routes."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response, status
from pydantic import BaseModel

from brain.agents.detector import (
    DetectionTimeoutError,
    detect_from_github,
)

router = APIRouter(prefix="/agents", tags=["agents"])


_DETECT_HEADERS = {"Cache-Control": "no-store, private"}


class DetectRequest(BaseModel):
    url: str


@router.post("/detect")
def detect_agent_repo(payload: DetectRequest, response: Response) -> dict:
    for key, value in _DETECT_HEADERS.items():
        response.headers[key] = value
    try:
        return detect_from_github(payload.url)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except DetectionTimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc)) from exc
