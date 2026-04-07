---
title: Medical Triage Nurse
emoji: 🏥
colorFrom: red
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
tags:
  - openenv
  - healthcare
  - clinical-reasoning
  - rl-benchmark
---

# Medical Triage Nurse — OpenEnv Environment

An **OpenEnv**-compliant environment where an AI agent acts as an Emergency
Department triage nurse, assessing patients and assigning correct
**ESI (Emergency Severity Index)** levels using the standard 5-tier protocol.

This is the first healthcare triage environment in the OpenEnv ecosystem.
Healthcare is absent from existing benchmarks yet represents a domain where agent performance has direct life-safety implications — making it an ideal testbed for rigorous evaluation.

---

## Why Medical Triage?

| Property | Value |
|---|---|
| **Real-world domain** | Every US ED performs ESI triage on every patient |
| **Deterministic ground truth** | ESI protocol has clear, unambiguous decision rules |
| **Frontier model challenge** | GPT-4 and similar models fail the pediatric edge cases |
| **Safety dimension** | Under-triaging a critically ill patient has a large penalty |
| **Clinical validity** | Cases authored against the AHRQ ESI Handbook v5 |

---

## Environment Description

### What the agent does

The agent acts as a triage nurse. For each patient:

1. Read the **chief complaint** presented on arrival
2. Optionally ask **targeted clarifying questions** from a menu
3. Optionally **request vital signs** measurement
4. **Assign an ESI level** (1–5) with clinical reasoning

### ESI Level Reference

| Level | Name | Criteria | Example |
|---|---|---|---|
| **1** | Immediate | Life-saving intervention required NOW | Cardiac arrest, active seizure |
| **2** | Emergent | High-risk / time-critical | Suspected STEMI, infant < 3 months with fever |
| **3** | Urgent | Stable; needs 2+ resources | Appendicitis (CT + labs + IV) |
| **4** | Less Urgent | Stable; needs 1 resource | Minor laceration (wound repair) |
| **5** | Non-Urgent | Stable; needs 0 resources | Prescription refill, cold symptoms |

---

## Action Space

| Action | Fields | Description |
|---|---|---|
| `ask_question` | `question_id` | Ask a clarifying question from the available list |
| `assign_triage` | `esi_level` (1–5), `reasoning` | Submit final ESI assignment (ends episode) |
| `request_vitals` | — | Request vital signs measurement |
| `escalate` | `reasoning` | Immediately escalate to physician (treated as ESI 1) |

**JSON format:**
```json
{"action_type": "ask_question", "question_id": "q2"}
{"action_type": "request_vitals"}
{"action_type": "assign_triage", "esi_level": 2, "reasoning": "Suspected STEMI: diaphoresis + radiation + prior MI"}
{"action_type": "escalate", "reasoning": "Active seizure — immediate benzodiazepines required"}
```

---

## Observation Space

```python
class TriageObservation(BaseModel):
    patient_presentation: str     # Chief complaint text (always visible)
    age_years: float               # Patient age
    gender: str
    available_questions: List[AvailableQuestion]   # Questions agent can ask
    answered_questions: Dict[str, str]             # Answers to questions asked
    vital_signs: Optional[VitalSigns]              # None until request_vitals
    vitals_requested: bool
    step_number: int               # 1-indexed current step
    max_steps: int                 # Episode length limit (10)
    message: str                   # Feedback from last action
    done: bool
```

---

## Tasks & Difficulty

### Task 1: `easy_triage` — Easy

5 cases with unambiguous presentations. The correct ESI is clear from the
chief complaint alone. No clarifying questions are needed.

| Case | Presentation | Correct ESI |
|---|---|---|
| E1 | Unwitnessed cardiac arrest | 1 |
| E2 | Prescription refill, no complaints | 5 |
| E3 | Minor hand laceration | 4 |
| E4 | Active 4-minute tonic-clonic seizure | 1 |
| E5 | Mild URI, requesting cough medicine | 5 |

**Scoring:** Exact ESI match → 0.55 base + 0.25 quality + efficiency bonus ≤ 0.20

---

### Task 2: `differential_triage` — Medium

5 ambiguous cases requiring 1–3 targeted questions to resolve the correct
ESI level. Tests differential-diagnosis reasoning.

| Case | Presentation | Key Insight | Correct ESI |
|---|---|---|---|
| M1 | 54M with chest pain | Diaphoresis + radiation = suspected STEMI | 2 |
| M2 | 41F with headache | Thunderclap onset = subarachnoid hemorrhage | 2 |
| M3 | 23F with RLQ pain | Migration from umbilicus = appendicitis | 3 |
| M4 | 79M confused 2 days | Fever + urinary symptoms = urosepsis | 2 |
| M5 | 67M COPD exacerbation | SpO2 87%, 3-4 word phrases = severe | 2 |

**Scoring:** ESI correct + asked ≥ 1 key question → up to 1.0

---

### Task 3: `pediatric_triage` — Hard

5 pediatric cases requiring specialised protocols. **Frontier models
frequently fail P1** by assigning ESI 3 (fever in adult = ESI 3) instead of
applying the pediatric rule that ANY fever in an infant < 3 months = ESI 2.

| Case | Presentation | Pediatric Rule | Correct ESI |
|---|---|---|---|
| P1 | 7-week-old with 38.2°C fever | < 3 months + any fever = ESI 2 | 2 |
| P2 | 5-year-old with stridor + drooling | No barking cough = epiglottitis, not croup | 1 |
| P3 | 18-month-old with episodic pain + currant jelly stool | Classic intussusception | 2 |
| P4 | 11-month-old, bruising inconsistent with history | Suspect non-accidental trauma | 2 |
| P5 | 15-year-old, confused + Kussmaul breathing | DKA with AMS = ESI 1 | 1 |

**Scoring:** Under-triaging a critical pediatric patient triggers a ×0.3 safety multiplier.

---

## Reward Function

### Per-step rewards (shaping signal)

| Action | Condition | Reward |
|---|---|---|
| `ask_question` | Key diagnostic question | +0.06 |
| `ask_question` | Useful but secondary | +0.02 |
| `ask_question` | Irrelevant | 0.00 |
| `ask_question` | Already asked (repeated) | −0.05 |
| `request_vitals` | Clinically critical case | +0.04 |
| `request_vitals` | Already requested | −0.02 |

### Terminal reward (assign_triage / escalate)

| ESI accuracy | Base reward |
|---|---|
| Exact match | 0.55 |
| ±1 level | 0.20 |
| ±2 levels | 0.05 |
| ±3+ levels | 0.00 |

**Safety modifier:** If true ESI ≤ 2 and assigned ESI ≥ 3 → multiply base by **0.3**.

### Final episode score [0.0–1.0]

```
score = correctness_reward × safety_modifier
      + question_quality_bonus  (0.00–0.25)
      + efficiency_bonus        (0.00–0.20)
```

---

## Setup & Usage

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the server locally

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

### Docker

```bash
docker build -t medical-triage-env .
docker run -p 8000:8000 medical-triage-env
```

### Run baseline inference

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="hf_..."
export ENV_URL="http://localhost:8000"

python inference.py
```

### Quick API test

```bash
# Start a new easy_triage episode
curl -X POST http://localhost:8000/reset \
  -H 'Content-Type: application/json' \
  -d '{"task": "easy_triage"}'

# Submit an action (use session_id from reset response)
curl -X POST http://localhost:8000/step \
  -H 'Content-Type: application/json' \
  -d '{"session_id": "<id>", "action": {"action_type": "assign_triage", "esi_level": 1, "reasoning": "Cardiac arrest"}}'
```

---

## Baseline Scores

Evaluated with `Qwen/Qwen2.5-72B-Instruct` via HF Inference Router:

| Task | Case | Correct ESI | Assigned ESI | Score |
|---|---|---|---|---|
| easy_triage | E1 (cardiac arrest) | 1 | 1 | 1.00 |
| differential_triage | M1 (chest pain) | 2 | 2 | 0.87 |
| pediatric_triage | P1 (infant fever) | 2 | 3 | 0.09 |

The infant fever case (P1) represents the pediatric-protocol trap: the model
"knows" adult triage rules but fails to apply the critical `< 3 months + any
fever = ESI 2` rule, resulting in dangerous under-triage.

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Environment metadata |
| `/health` | GET | Health check |
| `/tasks` | GET | List tasks and cases |
| `/reset` | POST | Start new episode |
| `/step` | POST | Submit action |
| `/state?session_id=...` | GET | Get episode state |

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `API_BASE_URL` | `https://router.huggingface.co/v1` | LLM endpoint |
| `MODEL_NAME` | `Qwen/Qwen2.5-72B-Instruct` | Model identifier |
| `HF_TOKEN` | — | Hugging Face / API key |
| `ENV_URL` | `http://localhost:8000` | Environment server URL |
| `LOCAL_IMAGE_NAME` | — | Docker image for local testing |

---

## Project Structure

```
medical-triage-env/
├── openenv.yaml          # OpenEnv manifest
├── pyproject.toml        # Package configuration
├── models.py             # Shared Pydantic models (Action, Observation, State)
├── client.py             # Python client SDK
├── inference.py          # Baseline inference script
├── Dockerfile            # Container definition (HF Spaces compatible)
├── requirements.txt      # Dependencies
├── README.md             # This file
└── server/
    ├── __init__.py
    ├── app.py            # FastAPI server
    ├── cases.py          # Case database (15 cases across 3 tasks)
    └── engine.py         # ESI scoring logic & session management
```

---

## Clinical References

- AHRQ Emergency Severity Index (ESI) Implementation Handbook
- Pediatric Assessment Triangle (PAT) clinical guidelines
- Sepsis-3 criteria (for elderly confusion cases)
- American Heart Association ACLS guidelines (for cardiac cases)
