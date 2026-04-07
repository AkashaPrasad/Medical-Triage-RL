"""
FastAPI server for the Medical Triage Nurse OpenEnv environment.

Endpoints
---------
POST /reset          Start a new triage episode.
POST /step           Submit one action and receive the next observation.
GET  /state          Get current episode state (requires session_id query param).
GET  /health         Health check (always 200).
GET  /               Environment metadata.
GET  /tasks          List available tasks and case counts.
"""

from __future__ import annotations

import sys
import os

# Ensure the project root is on sys.path so that `models` can be imported
# whether the server is started from the root or from the server/ subdirectory.
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
for _p in (_root, _here):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from models import EpisodeState, ResetRequest, ResetResult, StepRequest, StepResult
from server import cases as case_db
from server import engine

app = FastAPI(
    title="Medical Triage Nurse",
    description=(
        "An OpenEnv environment where an AI agent acts as an emergency department "
        "triage nurse, assessing patients using the Emergency Severity Index (ESI) protocol."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> Dict[str, str]:
    # "healthy" is the value expected by openenv validate_running_environment
    return {"status": "healthy"}


@app.get("/metadata")
def metadata() -> Dict[str, Any]:
    return {
        "name": "Medical Triage Nurse",
        "description": (
            "Emergency department triage environment using the ESI protocol. "
            "The agent acts as a triage nurse: gather patient information, ask "
            "targeted questions, and assign the correct ESI level (1-5)."
        ),
        "version": "1.0.0",
        "tasks": case_db.VALID_TASKS,
    }


@app.get("/schema")
def schema() -> Dict[str, Any]:
    from models import TriageAction, TriageObservation, EpisodeState
    return {
        "action": TriageAction.model_json_schema(),
        "observation": TriageObservation.model_json_schema(),
        "state": EpisodeState.model_json_schema(),
    }


@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": "Medical Triage Nurse",
        "version": "1.0.0",
        "description": (
            "Emergency department triage environment using the ESI protocol. "
            "The agent acts as a triage nurse: gather patient information, ask "
            "targeted questions, and assign the correct ESI level (1-5)."
        ),
        "tasks": case_db.VALID_TASKS,
        "esi_levels": {
            1: "Immediate — life-saving intervention required",
            2: "Emergent — high-risk, potential for rapid deterioration",
            3: "Urgent — stable, needs 2+ resources",
            4: "Less urgent — stable, needs 1 resource",
            5: "Non-urgent — stable, no resources needed",
        },
        "action_types": ["ask_question", "assign_triage", "request_vitals", "escalate"],
        "endpoints": {
            "POST /reset": "Start a new episode",
            "POST /step": "Submit an action",
            "GET  /state?session_id=...": "Get episode state",
            "GET  /tasks": "List available tasks",
        },
    }


@app.get("/tasks")
def list_tasks() -> Dict[str, Any]:
    difficulty_map = {
        "easy_triage": "easy",
        "differential_triage": "medium",
        "pediatric_triage": "hard",
        "mci_triage": "hard",
    }
    return {
        task: {
            "case_count": len(cases),
            "case_ids": [c.id for c in cases],
            "difficulty": difficulty_map.get(task, "medium"),
        }
        for task, cases in case_db.CASES_BY_TASK.items()
    }


@app.post("/reset", response_model=ResetResult)
def reset(req: ResetRequest = None) -> ResetResult:
    """
    Start a new triage episode.

    Body (all fields optional):
      task    — "easy_triage" | "differential_triage" | "pediatric_triage"
      case_id — specific case (e.g. "E1", "M2") or null for random
    """
    if req is None:
        req = ResetRequest()
    try:
        return engine.create_session(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/step", response_model=StepResult)
def step(req: StepRequest) -> StepResult:
    """
    Submit one action and receive the next observation + reward.

    Body:
      session_id — from /reset
      action     — TriageAction object
    """
    try:
        return engine.process_step(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/state", response_model=EpisodeState)
def state(session_id: str = Query(..., description="Session ID from /reset")) -> EpisodeState:
    """Return the current episode state for a given session."""
    try:
        return engine.get_state(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/mcp")
def mcp(request: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    MCP (Model Context Protocol) endpoint stub.
    Returns a JSON-RPC 2.0 envelope listing available environment tools.
    """
    return {
        "jsonrpc": "2.0",
        "id": (request or {}).get("id", 1),
        "result": {
            "tools": [
                {"name": "reset", "description": "Start a new triage episode"},
                {"name": "step", "description": "Submit a triage action"},
                {"name": "state", "description": "Get current episode state"},
            ]
        },
    }


# ---------------------------------------------------------------------------
# Entry point — required by openenv validate ([project.scripts] server = "server.app:main")
# ---------------------------------------------------------------------------


def main() -> None:
    """Start the uvicorn server. Called by 'uv run server' and openenv tooling."""
    import uvicorn
    uvicorn.run(
        "server.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()
