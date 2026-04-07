"""
Python client for the Medical Triage Nurse OpenEnv environment.

Usage
-----
# Connect to a running server (HF Space or local):
env = await MedicalTriageEnv.from_url("https://your-space.hf.space")

# Or start a local Docker container:
env = await MedicalTriageEnv.from_docker_image("medical-triage-env:latest")

# Run an episode:
result = await env.reset(task="easy_triage")
obs = result.observation

while not result.done:
    action = TriageAction(action_type=ActionType.ASSIGN_TRIAGE, esi_level=2)
    result = await env.step(action)

await env.close()
"""

from __future__ import annotations

import asyncio
import subprocess
import time
from typing import Optional

import httpx

from models import (
    ActionType,
    EpisodeState,
    ResetRequest,
    ResetResult,
    StepRequest,
    StepResult,
    TriageAction,
)

__all__ = ["MedicalTriageEnv", "TriageAction", "ActionType"]

_DEFAULT_PORT = 8000
_STARTUP_TIMEOUT = 60  # seconds


class MedicalTriageEnv:
    """Async HTTP client for the Medical Triage Nurse environment."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._session_id: Optional[str] = None
        self._container_id: Optional[str] = None
        self._client = httpx.AsyncClient(timeout=30.0)

    # ------------------------------------------------------------------
    # Factory class-methods
    # ------------------------------------------------------------------

    @classmethod
    async def from_url(cls, url: str) -> "MedicalTriageEnv":
        """Connect to an already-running server at *url*."""
        inst = cls(url)
        # Quick health check
        resp = await inst._client.get(f"{inst._base_url}/health")
        resp.raise_for_status()
        return inst

    @classmethod
    async def from_docker_image(
        cls,
        image_name: str,
        port: int = _DEFAULT_PORT,
    ) -> "MedicalTriageEnv":
        """
        Start a local Docker container from *image_name* and connect to it.

        The container is stopped and removed on close().
        """
        container_id = subprocess.check_output(
            [
                "docker", "run", "-d",
                "-p", f"{port}:{port}",
                "--rm",
                image_name,
            ],
            stderr=subprocess.DEVNULL,
        ).decode().strip()

        inst = cls(f"http://localhost:{port}")
        inst._container_id = container_id

        # Poll until the server is healthy
        deadline = time.time() + _STARTUP_TIMEOUT
        last_exc: Optional[Exception] = None
        while time.time() < deadline:
            try:
                r = await inst._client.get(f"{inst._base_url}/health", timeout=2.0)
                if r.status_code == 200:
                    return inst
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
            await asyncio.sleep(1.0)

        # Cleanup on failure
        subprocess.run(["docker", "stop", container_id], check=False, capture_output=True)
        raise RuntimeError(
            f"Server did not become healthy within {_STARTUP_TIMEOUT}s. "
            f"Last error: {last_exc}"
        )

    # ------------------------------------------------------------------
    # Environment API
    # ------------------------------------------------------------------

    async def reset(
        self,
        task: str = "easy_triage",
        case_id: Optional[str] = None,
    ) -> ResetResult:
        """Start a new episode and return the initial observation."""
        body = ResetRequest(task=task, case_id=case_id)
        resp = await self._client.post(
            f"{self._base_url}/reset",
            content=body.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        result = ResetResult.model_validate(resp.json())
        self._session_id = result.session_id
        return result

    async def step(self, action: TriageAction) -> StepResult:
        """Submit an action and receive the next observation + reward."""
        if self._session_id is None:
            raise RuntimeError("Call reset() before step().")
        body = StepRequest(session_id=self._session_id, action=action)
        resp = await self._client.post(
            f"{self._base_url}/step",
            content=body.model_dump_json(),
            headers={"Content-Type": "application/json"},
        )
        resp.raise_for_status()
        return StepResult.model_validate(resp.json())

    async def state(self) -> EpisodeState:
        """Return the current episode state."""
        if self._session_id is None:
            raise RuntimeError("Call reset() before state().")
        resp = await self._client.get(
            f"{self._base_url}/state",
            params={"session_id": self._session_id},
        )
        resp.raise_for_status()
        return EpisodeState.model_validate(resp.json())

    async def close(self) -> None:
        """Close the HTTP client and stop the Docker container (if started)."""
        await self._client.aclose()
        if self._container_id:
            subprocess.run(
                ["docker", "stop", self._container_id],
                check=False,
                capture_output=True,
            )
            self._container_id = None
