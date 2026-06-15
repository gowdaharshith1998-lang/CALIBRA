"""Tests for the agent detection module + /agents/detect endpoint."""

from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from brain.agents.detector import detect_from_github
from brain.local_api.server import build_app


def _make_mock_transport(handler):
    return httpx.MockTransport(handler)


def _route(method: str, url: str) -> tuple[str, str, str]:
    parsed = httpx.URL(url)
    return method.upper(), parsed.host, parsed.path


def test_url_validation_rejects_non_github(tmp_path):
    with pytest.raises(ValueError):
        detect_from_github("https://example.com/owner/repo")


def test_url_validation_rejects_garbage():
    with pytest.raises(ValueError):
        detect_from_github("not-a-url")


def test_langgraph_repo_detected():
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        host = request.url.host
        if host == "raw.githubusercontent.com" and path.endswith("/main/README.md"):
            return httpx.Response(200, text="# Demo\nUses langgraph for orchestration")
        if host == "raw.githubusercontent.com" and path.endswith("/main/requirements.txt"):
            return httpx.Response(200, text="langgraph>=0.1\nopenai>=1.0\n")
        if host == "raw.githubusercontent.com" and path.endswith("/main/pyproject.toml"):
            return httpx.Response(
                200, text='[project]\nname="demo"\ndependencies = ["langgraph>=0.1"]\n'
            )
        if host == "raw.githubusercontent.com":
            return httpx.Response(404)
        if host == "api.github.com" and "/contents" in path:
            return httpx.Response(
                200,
                json=[
                    {"type": "file", "name": "agent.py"},
                    {"type": "file", "name": "tools.py"},
                    {"type": "file", "name": "README.md"},
                ],
            )
        return httpx.Response(404)

    client = httpx.Client(transport=_make_mock_transport(handler))
    result = detect_from_github("https://github.com/demo/agent", client=client)
    client.close()

    assert result["framework"] == "LangGraph"
    assert result["confidence"] > 0.4
    assert result["language"] == "Python"
    assert any("langgraph" in item["match"].lower() for item in result["evidence"])
    assert result["compatibility"]["graph_engine"] == "compatible"
    assert result["compatibility"]["python_runtime"] == "compatible"


def test_crewai_repo_detected():
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        host = request.url.host
        if host == "raw.githubusercontent.com" and path.endswith("/main/README.md"):
            return httpx.Response(200, text="# CrewAI demo")
        if host == "raw.githubusercontent.com" and path.endswith("/main/requirements.txt"):
            return httpx.Response(200, text="crewai>=0.30\n")
        if host == "raw.githubusercontent.com":
            return httpx.Response(404)
        if host == "api.github.com":
            return httpx.Response(
                200,
                json=[{"type": "file", "name": "crew_runner.py"}],
            )
        return httpx.Response(404)

    client = httpx.Client(transport=_make_mock_transport(handler))
    result = detect_from_github("https://github.com/demo/crew", client=client)
    client.close()

    assert result["framework"] == "CrewAI"
    assert result["confidence"] >= 0.35


def test_repository_not_found():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    client = httpx.Client(transport=_make_mock_transport(handler))
    result = detect_from_github("https://github.com/none/missing", client=client)
    client.close()

    assert result["framework"] == "Unknown"
    assert result["confidence"] == 0.0
    assert result["evidence"][0]["file"] == "github_api"
    assert "not found" in result["evidence"][0]["match"].lower()


def test_multi_agent_detected_when_two_agent_classes():
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        host = request.url.host
        if host == "raw.githubusercontent.com" and path.endswith("/main/README.md"):
            return httpx.Response(200, text="autogen multi-agent demo")
        if host == "raw.githubusercontent.com" and path.endswith("/main/requirements.txt"):
            return httpx.Response(200, text="pyautogen>=0.2\n")
        if host == "raw.githubusercontent.com" and path.endswith("/main/agents.py"):
            return httpx.Response(
                200,
                text=(
                    "from autogen import ConversableAgent\n"
                    "class PlannerAgent: ...\n"
                    "class ExecutorAgent: ...\n"
                ),
            )
        if host == "raw.githubusercontent.com":
            return httpx.Response(404)
        if host == "api.github.com":
            return httpx.Response(
                200,
                json=[{"type": "file", "name": "agents.py"}],
            )
        return httpx.Response(404)

    client = httpx.Client(transport=_make_mock_transport(handler))
    result = detect_from_github("https://github.com/demo/multi", client=client)
    client.close()

    assert result["framework"] == "AutoGen"
    assert result["agent_type"] == "Multi-Agent"


def test_endpoint_returns_400_for_invalid_url(tmp_path):
    app = build_app(local_only=False, root=tmp_path, heartbeat_enabled=False)
    client = TestClient(app)
    response = client.post("/agents/detect", json={"url": "not-a-github-url"})
    assert response.status_code == 400


def test_endpoint_returns_detection_when_patched(tmp_path):
    app = build_app(local_only=False, root=tmp_path, heartbeat_enabled=False)
    client = TestClient(app)
    fake_result = {
        "framework": "LangGraph",
        "agent_type": "Single-Agent",
        "language": "Python",
        "confidence": 0.85,
        "evidence": [{"file": "requirements.txt", "match": "langgraph>=0.1"}],
        "compatibility": {
            "graph_engine": "compatible",
            "python_runtime": "compatible",
            "dependencies": "compatible",
            "system_requirements": "unknown",
        },
    }
    with patch("brain.local_api.routes_agents.detect_from_github", return_value=fake_result):
        response = client.post(
            "/agents/detect",
            json={"url": "https://github.com/demo/repo"},
        )
    assert response.status_code == 200
    assert response.headers.get("cache-control") == "no-store, private"
    data = response.json()
    assert data["framework"] == "LangGraph"
    assert data["confidence"] == 0.85
