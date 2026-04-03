"""
Shared Pydantic models for the Medical Triage Nurse OpenEnv environment.

Action space, observation space, and episode state definitions.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Action space
# ---------------------------------------------------------------------------


class ActionType(str, Enum):
    ASK_QUESTION = "ask_question"
    ASSIGN_TRIAGE = "assign_triage"
    REQUEST_VITALS = "request_vitals"
    ESCALATE = "escalate"


class TriageAction(BaseModel):
    """
    One action the agent can take in the triage environment.

    - ask_question: ask a clarifying question (set question_id)
    - assign_triage: submit a final ESI level (set esi_level + reasoning)
    - request_vitals: request vital signs measurement
    - escalate: immediately escalate to physician (treated as ESI 1/2)
    """

    action_type: ActionType
    question_id: Optional[str] = Field(None, description="ID of the question to ask")
    esi_level: Optional[int] = Field(None, ge=1, le=5, description="ESI level 1-5")
    reasoning: Optional[str] = Field(None, description="Clinical reasoning for the assignment")


# ---------------------------------------------------------------------------
# Observation space
# ---------------------------------------------------------------------------


class VitalSigns(BaseModel):
    """Patient vital signs, revealed when agent requests them."""

    heart_rate: Optional[int] = Field(None, description="Heart rate (bpm)")
    blood_pressure: Optional[str] = Field(None, description="BP as 'systolic/diastolic'")
    respiratory_rate: Optional[int] = Field(None, description="Breaths per minute")
    temperature_celsius: Optional[float] = Field(None, description="Temperature in °C")
    o2_saturation: Optional[int] = Field(None, description="SpO2 percentage")
    pain_scale: Optional[int] = Field(None, ge=0, le=10, description="Pain 0-10")
    glasgow_coma_scale: Optional[int] = Field(None, ge=3, le=15, description="GCS")


class AvailableQuestion(BaseModel):
    """A question the agent can choose to ask."""

    id: str
    question: str
    category: str  # e.g. "pain", "history", "symptoms", "mechanism"


class TriageObservation(BaseModel):
    """
    Everything the agent can observe at each step.

    Mirrors what a real triage nurse sees/knows:
    - Chief complaint (always visible)
    - A menu of clarifying questions (always visible)
    - Answers to questions already asked
    - Vital signs (only after request_vitals action)
    """

    patient_presentation: str = Field(description="Chief complaint and visible presentation")
    age_years: Optional[float] = Field(None, description="Patient age in years")
    gender: Optional[str] = Field(None, description="Patient gender")
    available_questions: List[AvailableQuestion] = Field(
        default_factory=list, description="Questions the agent can ask"
    )
    answered_questions: Dict[str, str] = Field(
        default_factory=dict, description="Answers to questions asked so far"
    )
    vital_signs: Optional[VitalSigns] = Field(
        None, description="Vital signs (None until request_vitals is called)"
    )
    vitals_requested: bool = Field(False, description="Whether vitals have been requested")
    step_number: int = Field(1, description="Current step number")
    max_steps: int = Field(10, description="Maximum steps per episode")
    triage_assigned: Optional[int] = Field(None, description="ESI level assigned (None until assigned)")
    message: str = Field("", description="Feedback from the last action taken")
    done: bool = Field(False, description="Whether the episode has ended")


# ---------------------------------------------------------------------------
# Episode state (for /state endpoint)
# ---------------------------------------------------------------------------


class EpisodeState(BaseModel):
    """Internal episode state returned by GET /state."""

    session_id: str
    task: str
    case_id: str
    step_number: int
    total_reward: float
    answered_question_ids: List[str]
    vitals_requested: bool
    triage_assigned: Optional[int]
    done: bool
    final_score: Optional[float] = None


# ---------------------------------------------------------------------------
# API request / response wrappers
# ---------------------------------------------------------------------------


class ResetRequest(BaseModel):
    task: Optional[str] = Field("easy_triage", description="Task name")
    case_id: Optional[str] = Field(None, description="Specific case ID, or None for random")


class ResetResult(BaseModel):
    session_id: str
    observation: TriageObservation
    done: bool = False


class StepRequest(BaseModel):
    session_id: str
    action: TriageAction


class StepResult(BaseModel):
    observation: TriageObservation
    reward: float
    done: bool
    info: Dict[str, Any]
