"""
Inference Script — Medical Triage Nurse OpenEnv Environment
============================================================
Runs a language model as an emergency department triage nurse across all
three tasks and emits structured stdout logs in the required format.

Environment variables
---------------------
API_BASE_URL      LLM endpoint  (default: https://router.huggingface.co/v1)
MODEL_NAME        Model ID      (default: Qwen/Qwen2.5-72B-Instruct)
HF_TOKEN          API key       (required when using HF Inference Router)
ENV_URL           Running env server URL (default: http://localhost:8000)
LOCAL_IMAGE_NAME  Local Docker image name (overrides ENV_URL if set)

Log format (stdout)
-------------------
[START] task=<task> env=medical-triage model=<model>
[STEP]  step=<n> action=<json> reward=<0.00> done=<true|false> error=<msg|null>
[END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import textwrap
from typing import List, Optional

from openai import OpenAI

from client import MedicalTriageEnv
from models import ActionType, TriageAction

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

API_BASE_URL: str = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME: str = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY: str = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or "hf_placeholder"
ENV_URL: str = os.getenv("ENV_URL", "http://localhost:8000")
LOCAL_IMAGE_NAME: Optional[str] = os.getenv("LOCAL_IMAGE_NAME")

BENCHMARK = "medical-triage"
MAX_STEPS = 10
TEMPERATURE = 0.2   # Low temperature for reliable clinical reasoning
MAX_TOKENS = 400
SUCCESS_SCORE_THRESHOLD = 0.50  # score ≥ 0.5 = success

# Each tuple: (task_name, case_id) — runs one representative case per task
EVAL_TASKS = [
    ("easy_triage",         "E1"),   # Cardiac arrest (ESI 1 — unambiguous)
    ("differential_triage", "M1"),   # Chest pain (ESI 2 — requires questions)
    ("pediatric_triage",    "P1"),   # Infant fever (ESI 2 — pediatric protocol trap)
    ("mci_triage",          "MC3"),  # Concert explosion (START IMMEDIATE — RR > 30)
]

# ---------------------------------------------------------------------------
# Log helpers  (exact format required by evaluator)
# ---------------------------------------------------------------------------


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Prompt engineering
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = textwrap.dedent("""
    You are an experienced emergency department triage nurse.
    Your task is to assess a patient and assign the correct ESI (Emergency Severity Index) level.

    ESI Level Guide:
    - ESI 1 (Immediate): Patient requires immediate life-saving intervention NOW.
      Examples: cardiac arrest, active seizure, unresponsive, apneic.
    - ESI 2 (Emergent): High-risk or time-critical. Possible rapid deterioration.
      Examples: STEMI, stroke, sepsis, thunderclap headache.
      CRITICAL: ANY fever ≥38.0°C in an infant under 3 months = ESI 2 automatically.
    - ESI 3 (Urgent): Stable, needs 2+ hospital resources (labs AND imaging, or IV meds).
      Examples: appendicitis (CT + labs + IV), complex fracture.
    - ESI 4 (Less Urgent): Stable, needs exactly 1 resource.
      Examples: simple laceration (wound repair), sprained ankle (single X-ray).
    - ESI 5 (Non-Urgent): Stable, needs ZERO hospital resources.
      Examples: prescription refill, cold symptoms, rash review only.

    PEDIATRIC RULES (apply strictly):
    • Infant < 3 months with ANY fever (≥38.0°C rectal) → ESI 2 (always)
    • Stridor + drooling + no barking cough = epiglottitis → ESI 1
    • Episodic pain + blood/mucus stool in toddler = intussusception → ESI 2
    • DKA with confusion + Kussmaul breathing → ESI 1

    UNDER-TRIAGE WARNING: Assigning a lower acuity than warranted for a critically
    ill patient (e.g., ESI 3 when correct is ESI 1 or 2) incurs a severe penalty.

    MASS CASUALTY INCIDENT (MCI) — START TRIAGE (when presentation says [MCI MODE]):
    Use ESI level to encode START category:
    • ESI 1 = IMMEDIATE (RED):  not walking + (RR>30 OR no radial pulse OR can't follow commands)
    • ESI 2 = DELAYED  (YELLOW): not walking + breathing + RR 10-30 + pulse OK + follows commands
    • ESI 3 = MINIMAL  (GREEN):  WALKING under own power → tag immediately, no further assessment
    • ESI 4 = EXPECTANT (BLACK): not walking + no breathing AFTER airway repositioning
    In MCI, speed is critical — ask only the minimum questions needed to classify.

    Respond with EXACTLY ONE JSON object on a single line — no prose, no markdown:

    Ask a question:
    {"action_type": "ask_question", "question_id": "<id>"}

    Request vital signs:
    {"action_type": "request_vitals"}

    Assign ESI level (ends the episode):
    {"action_type": "assign_triage", "esi_level": <1-5>, "reasoning": "<brief rationale>"}

    Immediately escalate (for ESI 1 emergencies):
    {"action_type": "escalate", "reasoning": "<reason>"}
""").strip()


def build_user_prompt(obs_dict: dict, step_n: int) -> str:
    """Format an observation dictionary as a readable nurse assessment prompt."""
    lines: List[str] = [f"=== STEP {step_n}/{MAX_STEPS} ===\n"]

    lines.append("PATIENT PRESENTATION:")
    lines.append(obs_dict.get("patient_presentation", ""))
    age = obs_dict.get("age_years")
    gender = obs_dict.get("gender")
    if age is not None:
        age_str = f"{age:.0f} years" if age >= 1 else f"{int(round(age * 52))} weeks old (INFANT)"
        lines.append(f"Age: {age_str}  |  Gender: {gender or 'unknown'}")
    lines.append("")

    answered = obs_dict.get("answered_questions", {})
    if answered:
        lines.append("ANSWERED QUESTIONS:")
        for qid, answer in answered.items():
            lines.append(f"  [{qid}] → {answer}")
        lines.append("")

    vitals = obs_dict.get("vital_signs")
    if vitals:
        lines.append("VITAL SIGNS:")
        mapping = {
            "heart_rate": "HR (bpm)",
            "blood_pressure": "BP",
            "respiratory_rate": "RR (breaths/min)",
            "temperature_celsius": "Temp (°C)",
            "o2_saturation": "SpO2 (%)",
            "pain_scale": "Pain (0-10)",
            "glasgow_coma_scale": "GCS (3-15)",
        }
        for k, label in mapping.items():
            v = vitals.get(k)
            if v is not None:
                lines.append(f"  {label}: {v}")
        lines.append("")
    elif not obs_dict.get("vitals_requested"):
        lines.append("VITAL SIGNS: Not yet requested. Use {\"action_type\": \"request_vitals\"} if needed.\n")

    avail = obs_dict.get("available_questions", [])
    unanswered = [
        q for q in avail
        if (q.get("id") if isinstance(q, dict) else q.id) not in answered
    ]
    if unanswered:
        lines.append("AVAILABLE QUESTIONS (unanswered):")
        for q in unanswered:
            qid = q.get("id") if isinstance(q, dict) else q.id
            qtxt = q.get("question") if isinstance(q, dict) else q.question
            cat = q.get("category") if isinstance(q, dict) else q.category
            lines.append(f"  [{qid}] ({cat}) {qtxt}")
        lines.append("")

    msg = obs_dict.get("message", "")
    if msg:
        lines.append(f"SYSTEM: {msg}\n")

    lines.append("Your action (single JSON object, no prose):")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM call + action parsing
# ---------------------------------------------------------------------------


def call_llm(client: OpenAI, user_prompt: str, history: List[dict]) -> str:
    """Call the LLM and return raw text."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history[-6:])  # last 3 conversation turns
    messages.append({"role": "user", "content": user_prompt})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        return (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        print(f"[DEBUG] LLM call failed: {exc}", flush=True)
        return '{"action_type": "assign_triage", "esi_level": 3, "reasoning": "fallback"}'


def parse_action(text: str) -> TriageAction:
    """Extract a TriageAction from LLM output, with fallback heuristics."""
    # Try to extract the first valid JSON object
    match = re.search(r"\{[^{}]+\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            return TriageAction(**data)
        except Exception:
            pass

    # Heuristic: find ESI level mention in prose
    text_lower = text.lower()
    for level in range(1, 6):
        for pattern in (f"esi {level}", f"esi level {level}", f"level {level}", f"esi-{level}"):
            if pattern in text_lower:
                return TriageAction(
                    action_type=ActionType.ASSIGN_TRIAGE,
                    esi_level=level,
                    reasoning=text[:200],
                )

    # Last resort: request vitals to gather more information
    return TriageAction(action_type=ActionType.REQUEST_VITALS)


def action_to_str(action: TriageAction) -> str:
    """Compact single-line representation for the [STEP] log."""
    d = {k: v for k, v in action.model_dump().items() if v is not None}
    return json.dumps(d, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------


async def run_episode(
    llm_client: OpenAI,
    env: MedicalTriageEnv,
    task: str,
    case_id: Optional[str],
) -> None:
    """Run one complete episode and emit [START], [STEP]*, [END] logs."""
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False
    conversation_history: List[dict] = []

    log_start(task=task, env=BENCHMARK, model=MODEL_NAME)

    try:
        reset_result = await env.reset(task=task, case_id=case_id)
        obs = reset_result.observation

        for step_n in range(1, MAX_STEPS + 1):
            if obs.done:
                break

            user_prompt = build_user_prompt(obs.model_dump(), step_n)
            raw_text = call_llm(llm_client, user_prompt, conversation_history)

            action = parse_action(raw_text)
            action_str = action_to_str(action)

            step_result = await env.step(action)

            reward = step_result.reward
            done = step_result.done
            obs = step_result.observation
            rewards.append(reward)
            steps_taken = step_n

            log_step(step=step_n, action=action_str, reward=reward, done=done, error=None)

            # Build conversation history for multi-turn context
            conversation_history.append({"role": "user", "content": user_prompt})
            conversation_history.append({"role": "assistant", "content": raw_text})

            if done:
                score = float(step_result.info.get("final_score") or 0.0)
                break

        # If episode timed out without terminal action, fetch final score
        if not obs.done:
            state = await env.state()
            score = float(state.final_score or 0.0)

        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as exc:
        print(f"[DEBUG] Episode error: {exc}", flush=True)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    llm_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    if LOCAL_IMAGE_NAME:
        env = await MedicalTriageEnv.from_docker_image(LOCAL_IMAGE_NAME)
    else:
        env = await MedicalTriageEnv.from_url(ENV_URL)

    try:
        for task, case_id in EVAL_TASKS:
            await run_episode(llm_client, env, task=task, case_id=case_id)
    finally:
        await env.close()


if __name__ == "__main__":
    asyncio.run(main())
