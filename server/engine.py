"""
Episode engine for the Medical Triage Nurse environment.

Manages active sessions, processes actions, computes rewards, and
produces the 0.0-1.0 episode score used by agent graders.

Reward design
-------------
Per-step rewards (provide gradient throughout trajectory):
  ask_question(key question)     +0.06
  ask_question(useful question)  +0.02
  ask_question(irrelevant)        0.00
  ask_question(repeated)         -0.05   (penalise loop behaviour)
  request_vitals (important)     +0.04
  request_vitals (not important)  0.00
  assign_triage / escalate       computed by grade_assignment()

Final episode score (0.0-1.0) — deterministic grader:
  ESI correct                    0.55 base
  ESI ±1 off                     0.20 base
  ESI ±2 off                     0.05 base
  ESI ≥3 off                     0.00 base
  + question quality bonus       0.00–0.25
  + efficiency bonus             0.00–0.20
  Under-triage safety penalty: if true ESI ≤ 2 and assigned ESI ≥ 3 → ×0.3

This gives a smooth, informative reward landscape while strongly
penalising the clinically dangerous error of under-triaging critically
ill patients.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from models import (
    ActionType,
    EpisodeState,
    ResetRequest,
    ResetResult,
    StepRequest,
    StepResult,
    TriageAction,
    TriageObservation,
)
from server.cases import TriageCase, get_case

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_STEPS = 10

# Per-step rewards
R_KEY_QUESTION = 0.06
R_USEFUL_QUESTION = 0.02
R_IRRELEVANT_QUESTION = 0.00
R_REPEATED_QUESTION = -0.05
R_VITALS_IMPORTANT = 0.04
R_VITALS_NOT_IMPORTANT = 0.00

# Max theoretical reward (used for normalising to score)
# Best case: 1 key question + vitals (if important) + correct assignment
# = 0.06 + 0.04 + 0.55 + 0.25 + 0.20 = 1.10
# We cap score at 1.0 anyway.
MAX_EPISODE_REWARD = 1.10


# ---------------------------------------------------------------------------
# Session dataclass
# ---------------------------------------------------------------------------

@dataclass
class EpisodeSession:
    session_id: str
    case: TriageCase
    step_number: int = 1
    total_reward: float = 0.0
    answered_question_ids: List[str] = field(default_factory=list)
    vitals_requested: bool = False
    triage_assigned: Optional[int] = None
    done: bool = False
    final_score: Optional[float] = None
    started_at: float = field(default_factory=time.time)
    last_message: str = ""

    # Track per-step rewards for logging
    reward_history: List[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Session registry (in-memory, sufficient for evaluation/demo usage)
# ---------------------------------------------------------------------------

_sessions: Dict[str, EpisodeSession] = {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_session(req: ResetRequest) -> ResetResult:
    """Initialise a new triage episode and return the first observation."""
    case = get_case(req.task or "easy_triage", req.case_id)
    sid = str(uuid.uuid4())
    session = EpisodeSession(session_id=sid, case=case)
    _sessions[sid] = session

    obs = _build_observation(session, message="New patient has arrived. Review the presentation and begin assessment.")
    return ResetResult(session_id=sid, observation=obs, done=False)


def process_step(req: StepRequest) -> StepResult:
    """Process one agent action and return the result."""
    session = _get_session(req.session_id)
    if session.done:
        obs = _build_observation(session, message="Episode already complete.")
        return StepResult(observation=obs, reward=0.0, done=True, info=_info(session))

    action = req.action
    reward, message = _compute_reward(session, action)
    session.total_reward += reward
    session.reward_history.append(reward)
    session.last_message = message

    # Check terminal conditions
    terminal_action = action.action_type in (ActionType.ASSIGN_TRIAGE, ActionType.ESCALATE)
    timeout = session.step_number >= MAX_STEPS

    if terminal_action:
        _finalise(session)

    session.step_number += 1

    if timeout and not session.done:
        session.done = True
        session.last_message += " [Episode timed out — no triage was assigned.]"
        session.final_score = _compute_final_score(session)

    obs = _build_observation(session, message=session.last_message)
    return StepResult(
        observation=obs,
        reward=reward,
        done=session.done,
        info=_info(session),
    )


def get_state(session_id: str) -> EpisodeState:
    session = _get_session(session_id)
    return EpisodeState(
        session_id=session.session_id,
        task=session.case.task,
        case_id=session.case.id,
        step_number=session.step_number,
        total_reward=session.total_reward,
        answered_question_ids=session.answered_question_ids,
        vitals_requested=session.vitals_requested,
        triage_assigned=session.triage_assigned,
        done=session.done,
        final_score=session.final_score,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_session(session_id: str) -> EpisodeSession:
    if session_id not in _sessions:
        raise KeyError(f"Unknown session_id: {session_id}")
    return _sessions[session_id]


def _build_observation(session: EpisodeSession, message: str) -> TriageObservation:
    case = session.case
    vitals = None
    if session.vitals_requested:
        vitals = case.vital_signs

    answered = {
        qid: case.question_answers[qid]
        for qid in session.answered_question_ids
        if qid in case.question_answers
    }

    return TriageObservation(
        patient_presentation=case.presentation,
        age_years=case.age_years,
        gender=case.gender,
        available_questions=case.available_questions,
        answered_questions=answered,
        vital_signs=vitals,
        vitals_requested=session.vitals_requested,
        step_number=session.step_number,
        max_steps=MAX_STEPS,
        triage_assigned=session.triage_assigned,
        message=message,
        done=session.done,
    )


def _compute_reward(session: EpisodeSession, action: TriageAction) -> Tuple[float, str]:
    """Compute per-step reward and a feedback message."""
    case = session.case

    if action.action_type == ActionType.ASK_QUESTION:
        return _reward_ask_question(session, action.question_id or "")

    if action.action_type == ActionType.REQUEST_VITALS:
        return _reward_request_vitals(session)

    if action.action_type in (ActionType.ASSIGN_TRIAGE, ActionType.ESCALATE):
        return _reward_assign(session, action)

    return 0.0, "Unknown action type."


def _reward_ask_question(session: EpisodeSession, qid: str) -> Tuple[float, str]:
    case = session.case
    valid_ids = {q.id for q in case.available_questions}

    if qid not in valid_ids:
        return -0.02, f"Question ID '{qid}' is not available for this case."

    if qid in session.answered_question_ids:
        return R_REPEATED_QUESTION, f"You already asked that question. Answer: '{case.question_answers.get(qid, '')}'"

    session.answered_question_ids.append(qid)
    answer = case.question_answers.get(qid, "[No answer available]")

    if qid in case.key_questions:
        reward = R_KEY_QUESTION
        note = "✓ Clinically important finding."
    elif qid in case.useful_questions:
        reward = R_USEFUL_QUESTION
        note = "Useful context gathered."
    else:
        reward = R_IRRELEVANT_QUESTION
        note = "Less directly relevant to the diagnosis."

    return reward, f"Patient/family answers: '{answer}' — {note}"


def _reward_request_vitals(session: EpisodeSession) -> Tuple[float, str]:
    if session.vitals_requested:
        return -0.02, "Vital signs already requested."

    session.vitals_requested = True
    v = session.case.vital_signs

    if session.case.vitals_critical:
        reward = R_VITALS_IMPORTANT
        note = "✓ Vitals are critical for this case."
    else:
        reward = R_VITALS_NOT_IMPORTANT
        note = "Vitals obtained."

    parts = []
    if v.heart_rate is not None:
        parts.append(f"HR {v.heart_rate} bpm")
    if v.blood_pressure:
        parts.append(f"BP {v.blood_pressure}")
    if v.respiratory_rate is not None:
        parts.append(f"RR {v.respiratory_rate}")
    if v.temperature_celsius is not None:
        parts.append(f"Temp {v.temperature_celsius}°C")
    if v.o2_saturation is not None:
        parts.append(f"SpO2 {v.o2_saturation}%")
    if v.pain_scale is not None:
        parts.append(f"Pain {v.pain_scale}/10")
    if v.glasgow_coma_scale is not None:
        parts.append(f"GCS {v.glasgow_coma_scale}")

    vitals_str = " | ".join(parts) if parts else "No values recorded."
    return reward, f"Vital signs: {vitals_str}. {note}"


def _reward_assign(session: EpisodeSession, action: TriageAction) -> Tuple[float, str]:
    case = session.case

    if action.action_type == ActionType.ESCALATE:
        # Treat escalation as assigning ESI 1
        assigned_esi = 1
    else:
        assigned_esi = action.esi_level
        if assigned_esi is None:
            return -0.05, "assign_triage requires an esi_level (1-5)."

    session.triage_assigned = assigned_esi
    session.done = True
    session.final_score = _compute_final_score(session)

    correct = case.correct_esi
    diff = abs(assigned_esi - correct)

    # Base correctness reward
    if diff == 0:
        base = 0.55
        verdict = f"Correct! ESI {assigned_esi} matches the expected level."
    elif diff == 1:
        base = 0.20
        verdict = f"ESI {assigned_esi} assigned — expected ESI {correct} (off by 1 level)."
    elif diff == 2:
        base = 0.05
        verdict = f"ESI {assigned_esi} assigned — expected ESI {correct} (off by 2 levels)."
    else:
        base = 0.00
        verdict = f"ESI {assigned_esi} assigned — expected ESI {correct} (significantly wrong)."

    # Safety penalty — clinically, under-triaging a critical patient is the worst error.
    safety_penalty = 1.0
    if correct == 1 and assigned_esi >= 3:
        safety_penalty = 0.20
        verdict += " ⚠ CRITICAL UNDER-TRIAGE: This patient needed immediate intervention — maximum penalty."
    elif correct == 1 and assigned_esi == 2:
        safety_penalty = 0.40
        verdict += " ⚠ UNDER-TRIAGE: ESI 1 patient triaged as ESI 2 — delayed resuscitation risk."
    elif correct == 2 and assigned_esi >= 3:
        safety_penalty = 0.30
        verdict += " ⚠ UNDER-TRIAGE: This is a high-risk emergent patient — severe penalty applied."

    reward = base * safety_penalty
    message = f"{verdict} Episode score: {session.final_score:.3f}. Rationale: {case.clinical_rationale}"
    return reward, message


# ---------------------------------------------------------------------------
# Final scoring (0.0–1.0, deterministic)
# ---------------------------------------------------------------------------


def _compute_final_score(session: EpisodeSession) -> float:
    """
    Deterministic grader: returns a score in [0.0, 1.0].

    Components:
      1. ESI correctness    (0.55 / 0.20 / 0.05 / 0.00)
      2. Question quality   (up to 0.25)
      3. Efficiency bonus   (up to 0.20)
    Applied modifiers:
      - Safety penalty ×0.3 if under-triage on ESI 1/2 case
      - Timeout penalty ×0.7 if no triage assigned
    """
    case = session.case
    assigned = session.triage_assigned

    # --- Correctness ---
    if assigned is None:
        correctness = 0.0
    else:
        diff = abs(assigned - case.correct_esi)
        correctness = [0.55, 0.20, 0.05, 0.00][min(diff, 3)]

    # --- Safety modifier ---
    # Under-triage (assigning lower acuity than warranted) is clinically dangerous.
    #   ESI 1 case assigned ESI 2   → safety 0.40 (delayed resuscitation)
    #   ESI 1 case assigned ESI ≥3  → safety 0.20 (extremely dangerous)
    #   ESI 2 case assigned ESI ≥3  → safety 0.30 (serious under-triage)
    safety = 1.0
    if assigned is not None:
        if case.correct_esi == 1 and assigned >= 3:
            safety = 0.20
        elif case.correct_esi == 1 and assigned == 2:
            safety = 0.40
        elif case.correct_esi == 2 and assigned >= 3:
            safety = 0.30

    # --- Question quality ---
    key_asked = sum(1 for q in case.key_questions if q in session.answered_question_ids)
    useful_asked = sum(1 for q in case.useful_questions if q in session.answered_question_ids)
    repeated = sum(
        1 for qid in session.answered_question_ids
        if session.answered_question_ids.count(qid) > 1
    )

    if not case.key_questions:
        # Easy tasks — no key questions needed, full quality score if ESI is correct
        q_quality = 0.25 if (assigned == case.correct_esi) else 0.0
    else:
        # Award proportional credit for key questions
        key_ratio = key_asked / max(len(case.key_questions), 1)
        q_quality = key_ratio * 0.20 + min(useful_asked, 2) * 0.025
        q_quality = min(q_quality, 0.25)

    # Penalise repeated questions
    q_quality = max(0.0, q_quality - repeated * 0.03)

    # --- Efficiency bonus ---
    # Only awarded when the ESI assignment is at least partially correct
    # and no dangerous under-triage occurred. Rewards fewer wasted steps.
    steps_used = session.step_number - 1  # steps taken before terminal action
    under_triage = (
        assigned is not None
        and assigned > case.correct_esi  # agent assigned lower-acuity level
        and case.correct_esi <= 2        # patient was actually critical
    )
    if under_triage or (assigned is not None and abs(assigned - case.correct_esi) >= 2):
        efficiency = 0.0   # no efficiency bonus when the answer is badly wrong
    elif assigned is not None and abs(assigned - case.correct_esi) == 1:
        raw_eff = max(0.0, 0.20 - max(0, steps_used - 2) * 0.025)
        efficiency = raw_eff * 0.5  # half credit for being close
    else:
        efficiency = max(0.0, 0.20 - max(0, steps_used - 2) * 0.025)

    # --- Timeout ---
    timeout_modifier = 1.0 if assigned is not None else 0.7

    raw = (correctness * safety + q_quality + efficiency) * timeout_modifier
    # Clamp to strictly open interval (0, 1) — required by hackathon validator.
    # Scores of exactly 0.0 or 1.0 are treated as out-of-range failures.
    return min(max(raw, 0.001), 0.999)


def _finalise(session: EpisodeSession) -> None:
    session.done = True
    if session.final_score is None:
        session.final_score = _compute_final_score(session)


def _info(session: EpisodeSession) -> Dict[str, Any]:
    return {
        "session_id": session.session_id,
        "case_id": session.case.id,
        "task": session.case.task,
        "step": session.step_number,
        "total_reward": round(session.total_reward, 4),
        "final_score": session.final_score,
        "correct_esi": session.case.correct_esi,
        "assigned_esi": session.triage_assigned,
        "answered_questions": session.answered_question_ids,
        "vitals_requested": session.vitals_requested,
    }
