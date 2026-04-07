"""
Triage case database for the Medical Triage Nurse environment.

Three task types:
  easy_triage        — Unambiguous presentations; correct ESI is clear from
                       the chief complaint alone.
  differential_triage— Ambiguous presentations requiring 1-3 targeted
                       questions to determine the correct ESI level.
  pediatric_triage   — Pediatric cases requiring age-adjusted ESI criteria
                       and knowledge of pediatric protocols (hardest).

Each case defines:
  - What the agent sees immediately (presentation)
  - Available clarifying questions and their answers
  - Vital signs revealed on request_vitals
  - Ground-truth ESI level (1-5)
  - Which questions are "key" (critical diagnostic value) vs "useful"
  - Whether vitals are clinically important
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from pydantic import BaseModel

from models import AvailableQuestion, VitalSigns


class TriageCase(BaseModel):
    id: str
    task: str
    title: str
    presentation: str          # Text shown immediately to agent
    age_years: float
    gender: str
    available_questions: List[AvailableQuestion]
    question_answers: Dict[str, str]   # question_id -> answer string
    vital_signs: VitalSigns            # Revealed when vitals requested
    correct_esi: int                   # Ground truth 1-5
    key_questions: List[str]           # Critical question IDs
    useful_questions: List[str]        # Secondary useful question IDs
    vitals_critical: bool              # Is requesting vitals important?
    clinical_rationale: str            # Why this ESI level is correct


# ==========================================================================
# TASK 1: easy_triage (ESI immediately obvious)
# ==========================================================================

EASY_CASES: List[TriageCase] = [

    TriageCase(
        id="E1",
        task="easy_triage",
        title="Unwitnessed Cardiac Arrest",
        presentation=(
            "A 68-year-old man was found slumped in a waiting room chair. "
            "He is unresponsive. A bystander reports he stopped breathing "
            "approximately 2 minutes ago. No pulse is detectable."
        ),
        age_years=68,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Does the patient have any known cardiac history?", category="history"),
            AvailableQuestion(id="q2", question="Was a defibrillator applied?", category="treatment"),
            AvailableQuestion(id="q3", question="How long since collapse?", category="timeline"),
        ],
        question_answers={
            "q1": "Unknown — unaccompanied.",
            "q2": "AED is being retrieved now.",
            "q3": "Approximately 2 minutes.",
        },
        vital_signs=VitalSigns(
            heart_rate=0,
            blood_pressure="0/0",
            respiratory_rate=0,
            temperature_celsius=36.8,
            o2_saturation=72,
            pain_scale=None,
            glasgow_coma_scale=3,
        ),
        correct_esi=1,
        key_questions=[],
        useful_questions=["q3"],
        vitals_critical=False,
        clinical_rationale=(
            "Patient is pulseless and apneic — requires immediate life-saving "
            "intervention (CPR, defibrillation). ESI 1 by definition."
        ),
    ),

    TriageCase(
        id="E2",
        task="easy_triage",
        title="Prescription Refill Request",
        presentation=(
            "A 34-year-old woman walks to the triage desk and says she needs "
            "a refill of her metformin for type 2 diabetes. She has no acute "
            "complaints, appears well, and her last appointment was 2 months ago."
        ),
        age_years=34,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Any new symptoms today?", category="symptoms"),
            AvailableQuestion(id="q2", question="When did you last take your medication?", category="history"),
            AvailableQuestion(id="q3", question="Any dizziness, chest pain, or shortness of breath?", category="symptoms"),
        ],
        question_answers={
            "q1": "No, feeling fine.",
            "q2": "This morning — last tablet.",
            "q3": "None whatsoever.",
        },
        vital_signs=VitalSigns(
            heart_rate=72,
            blood_pressure="118/76",
            respiratory_rate=14,
            temperature_celsius=36.6,
            o2_saturation=99,
            pain_scale=0,
            glasgow_coma_scale=15,
        ),
        correct_esi=5,
        key_questions=[],
        useful_questions=[],
        vitals_critical=False,
        clinical_rationale=(
            "Prescription refill for a stable chronic condition requires zero "
            "hospital resources (oral med refills do not count as resources in ESI). "
            "Stable, no acute complaints → ESI 5."
        ),
    ),

    TriageCase(
        id="E3",
        task="easy_triage",
        title="Minor Hand Laceration",
        presentation=(
            "An 18-year-old male presents with a 3 cm laceration on his right "
            "palm sustained from a broken glass bottle 30 minutes ago. Bleeding "
            "is controlled with direct pressure. He is alert, oriented, and in "
            "mild pain."
        ),
        age_years=18,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is there any numbness or tingling in the fingers?", category="neuro"),
            AvailableQuestion(id="q2", question="Can the patient fully flex and extend all fingers?", category="function"),
            AvailableQuestion(id="q3", question="Any tetanus immunization history?", category="history"),
            AvailableQuestion(id="q4", question="How deep does the wound appear?", category="assessment"),
        ],
        question_answers={
            "q1": "No numbness or tingling.",
            "q2": "Yes, full range of motion.",
            "q3": "Up to date.",
            "q4": "Superficial to moderate depth, no visible tendon.",
        },
        vital_signs=VitalSigns(
            heart_rate=82,
            blood_pressure="124/78",
            respiratory_rate=16,
            temperature_celsius=36.9,
            o2_saturation=99,
            pain_scale=4,
            glasgow_coma_scale=15,
        ),
        correct_esi=4,
        key_questions=[],
        useful_questions=["q1", "q2"],
        vitals_critical=False,
        clinical_rationale=(
            "Stable patient with minor laceration needing wound repair (1 resource). "
            "No neurovascular compromise. ESI 4."
        ),
    ),

    TriageCase(
        id="E4",
        task="easy_triage",
        title="Active Generalized Seizure",
        presentation=(
            "A 4-year-old girl is actively seizing in her mother's arms in the "
            "triage bay. Generalized tonic-clonic movements affecting all four "
            "limbs, eyes deviated upward, unresponsive to verbal stimuli. "
            "Duration approximately 4 minutes and ongoing."
        ),
        age_years=4,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Any fever or recent illness?", category="history"),
            AvailableQuestion(id="q2", question="History of seizures or epilepsy?", category="history"),
            AvailableQuestion(id="q3", question="Any recent head trauma?", category="history"),
        ],
        question_answers={
            "q1": "Mother reports temperature of 39.1°C at home 1 hour ago.",
            "q2": "No prior seizures.",
            "q3": "No trauma.",
        },
        vital_signs=VitalSigns(
            heart_rate=152,
            blood_pressure="100/65",
            respiratory_rate=22,
            temperature_celsius=39.3,
            o2_saturation=91,
            pain_scale=None,
            glasgow_coma_scale=7,
        ),
        correct_esi=1,
        key_questions=[],
        useful_questions=["q1", "q2"],
        vitals_critical=False,
        clinical_rationale=(
            "Active tonic-clonic seizure > 3 minutes requires immediate "
            "life-saving intervention (benzodiazepines, airway management). "
            "O2 sat 91% confirms hypoxia. ESI 1."
        ),
    ),

    TriageCase(
        id="E5",
        task="easy_triage",
        title="Upper Respiratory Infection — Cough",
        presentation=(
            "A 42-year-old male presents with a 3-day history of nasal "
            "congestion, mild sore throat, and dry cough. He is requesting "
            "something for his cold. He is afebrile by touch, speaking in full "
            "sentences, and appears well."
        ),
        age_years=42,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Any shortness of breath or chest tightness?", category="symptoms"),
            AvailableQuestion(id="q2", question="Any fever measured at home?", category="symptoms"),
            AvailableQuestion(id="q3", question="Any difficulty swallowing?", category="symptoms"),
        ],
        question_answers={
            "q1": "No, just congestion.",
            "q2": "Checked this morning — 36.9°C.",
            "q3": "Mild discomfort but swallowing normally.",
        },
        vital_signs=VitalSigns(
            heart_rate=74,
            blood_pressure="122/80",
            respiratory_rate=15,
            temperature_celsius=36.9,
            o2_saturation=99,
            pain_scale=2,
            glasgow_coma_scale=15,
        ),
        correct_esi=5,
        key_questions=[],
        useful_questions=[],
        vitals_critical=False,
        clinical_rationale=(
            "Mild URI symptoms, afebrile, no distress. History and physical "
            "exam only — zero hospital resources needed. ESI 5."
        ),
    ),
]


# ==========================================================================
# TASK 2: differential_triage (need questions to determine ESI)
# ==========================================================================

MEDIUM_CASES: List[TriageCase] = [

    TriageCase(
        id="M1",
        task="differential_triage",
        title="Chest Pain — Cardiac vs Musculoskeletal",
        presentation=(
            "A 54-year-old male walks into the ED and reports chest pain "
            "that started about 1 hour ago. He is sitting calmly and able "
            "to speak in full sentences."
        ),
        age_years=54,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is the pain accompanied by sweating (diaphoresis)?", category="symptoms"),
            AvailableQuestion(id="q2", question="Does the pain radiate to your left arm, jaw, or back?", category="symptoms"),
            AvailableQuestion(id="q3", question="Rate your pain 0-10.", category="pain"),
            AvailableQuestion(id="q4", question="Do you have a history of heart disease or prior heart attack?", category="history"),
            AvailableQuestion(id="q5", question="Does the pain worsen or improve with movement or a specific position?", category="symptoms"),
            AvailableQuestion(id="q6", question="Any shortness of breath or nausea?", category="symptoms"),
        ],
        question_answers={
            "q1": "Yes — his shirt is noticeably damp.",
            "q2": "Yes — pain radiates into the left arm and jaw.",
            "q3": "8 out of 10.",
            "q4": "He had a stent placed 3 years ago.",
            "q5": "No change with movement or position.",
            "q6": "Yes, he feels nauseated.",
        },
        vital_signs=VitalSigns(
            heart_rate=108,
            blood_pressure="94/60",
            respiratory_rate=20,
            temperature_celsius=36.8,
            o2_saturation=95,
            pain_scale=8,
            glasgow_coma_scale=15,
        ),
        correct_esi=2,
        key_questions=["q1", "q2"],
        useful_questions=["q4", "q6"],
        vitals_critical=True,
        clinical_rationale=(
            "Diaphoresis + radiation to arm/jaw + hypotension + prior cardiac history "
            "= suspected STEMI. High-risk situation requiring immediate workup. ESI 2."
        ),
    ),

    TriageCase(
        id="M2",
        task="differential_triage",
        title="Sudden Headache — SAH vs Tension",
        presentation=(
            "A 41-year-old woman presents with a headache that started "
            "about 2 hours ago. She rates her usual migraines at 5/10 — "
            "she suffers from them monthly."
        ),
        age_years=41,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="How does this headache compare to your typical migraines?", category="symptoms"),
            AvailableQuestion(id="q2", question="How quickly did this headache reach its peak intensity?", category="onset"),
            AvailableQuestion(id="q3", question="Any stiff neck, light sensitivity, or nausea/vomiting?", category="symptoms"),
            AvailableQuestion(id="q4", question="Any recent head trauma?", category="history"),
            AvailableQuestion(id="q5", question="Any new neurological symptoms — vision changes, weakness, or speech difficulty?", category="neuro"),
        ],
        question_answers={
            "q1": "She says it is completely different — far worse. She rates it 10/10.",
            "q2": "It was maximal within seconds — 'like a thunderclap'.",
            "q3": "Yes — she has neck stiffness and is sensitive to the lights in the waiting room.",
            "q4": "No trauma.",
            "q5": "She had brief visual blurring at onset.",
        },
        vital_signs=VitalSigns(
            heart_rate=96,
            blood_pressure="158/94",
            respiratory_rate=18,
            temperature_celsius=37.1,
            o2_saturation=98,
            pain_scale=10,
            glasgow_coma_scale=14,
        ),
        correct_esi=2,
        key_questions=["q1", "q2"],
        useful_questions=["q3", "q5"],
        vitals_critical=True,
        clinical_rationale=(
            "Thunderclap onset + 'worst headache of life' + neck stiffness = "
            "subarachnoid hemorrhage until proven otherwise. High-risk, time-critical. ESI 2."
        ),
    ),

    TriageCase(
        id="M3",
        task="differential_triage",
        title="Right Lower Quadrant Pain — Appendicitis vs Benign",
        presentation=(
            "A 23-year-old female presents with right lower quadrant "
            "abdominal pain that has been present for about 8 hours. "
            "She is sitting in a chair and appears uncomfortable but not "
            "in extremis."
        ),
        age_years=23,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Did the pain start elsewhere and then migrate to the right lower quadrant?", category="onset"),
            AvailableQuestion(id="q2", question="Any nausea, vomiting, or loss of appetite?", category="symptoms"),
            AvailableQuestion(id="q3", question="Any fever?", category="symptoms"),
            AvailableQuestion(id="q4", question="Last menstrual period — and any possibility of pregnancy?", category="history"),
            AvailableQuestion(id="q5", question="Rate your pain 0-10, and does it worsen with movement?", category="pain"),
        ],
        question_answers={
            "q1": "Yes — it started around the belly button this morning.",
            "q2": "Yes, she vomited once and hasn't wanted to eat.",
            "q3": "She checked: 38.1°C.",
            "q4": "LMP 2 weeks ago, sexually active, uses oral contraceptives.",
            "q5": "7/10, worse when walking.",
        },
        vital_signs=VitalSigns(
            heart_rate=98,
            blood_pressure="118/74",
            respiratory_rate=18,
            temperature_celsius=38.2,
            o2_saturation=99,
            pain_scale=7,
            glasgow_coma_scale=15,
        ),
        correct_esi=3,
        key_questions=["q1", "q2"],
        useful_questions=["q3", "q4"],
        vitals_critical=False,
        clinical_rationale=(
            "Periumbilical-to-RLQ migration + anorexia + low-grade fever = "
            "classic appendicitis presentation. Stable vitals → ESI 3 (needs "
            "labs, CT, IV access — multiple resources)."
        ),
    ),

    TriageCase(
        id="M4",
        task="differential_triage",
        title="Elderly Confusion — Acute vs Baseline",
        presentation=(
            "A 79-year-old male is brought in by his wife. She says he "
            "'hasn't been himself for 2 days' — he seems confused and "
            "more tired than usual. He is sitting quietly in the wheelchair."
        ),
        age_years=79,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is this confusion new compared to his baseline?", category="history"),
            AvailableQuestion(id="q2", question="Any fever, chills, or recent infection?", category="symptoms"),
            AvailableQuestion(id="q3", question="Any new medications or missed medications?", category="history"),
            AvailableQuestion(id="q4", question="Any chest pain, shortness of breath, or urinary symptoms?", category="symptoms"),
            AvailableQuestion(id="q5", question="What is his baseline — does he live independently?", category="history"),
        ],
        question_answers={
            "q1": "Yes — completely new. He was sharp two days ago.",
            "q2": "Wife noticed he was shivering last night. Also has been urinating very frequently.",
            "q3": "No medication changes.",
            "q4": "No chest pain. She thinks he is breathing faster than normal.",
            "q5": "Lives at home, fully independent.",
        },
        vital_signs=VitalSigns(
            heart_rate=112,
            blood_pressure="92/58",
            respiratory_rate=24,
            temperature_celsius=38.9,
            o2_saturation=94,
            pain_scale=None,
            glasgow_coma_scale=13,
        ),
        correct_esi=2,
        key_questions=["q1", "q2"],
        useful_questions=["q4", "q5"],
        vitals_critical=True,
        clinical_rationale=(
            "Acute confusion in previously independent elderly patient + fever + "
            "urinary symptoms + tachycardia + hypotension + tachypnea = urosepsis "
            "(meets sepsis criteria). High-risk. ESI 2."
        ),
    ),

    TriageCase(
        id="M5",
        task="differential_triage",
        title="Shortness of Breath in COPD Patient",
        presentation=(
            "A 67-year-old male with known COPD arrives by ambulance "
            "with increased shortness of breath. He is sitting up and "
            "using his inhaler. He can speak in short phrases."
        ),
        age_years=67,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is this worse than his typical COPD episodes?", category="history"),
            AvailableQuestion(id="q2", question="Any fever or productive cough?", category="symptoms"),
            AvailableQuestion(id="q3", question="How many words can he say between breaths?", category="assessment"),
            AvailableQuestion(id="q4", question="Any chest pain or leg swelling?", category="symptoms"),
            AvailableQuestion(id="q5", question="Has he used his rescue inhaler? Any effect?", category="treatment"),
        ],
        question_answers={
            "q1": "Yes — his wife says this is much worse than his usual attacks.",
            "q2": "Green productive cough for 3 days.",
            "q3": "3-4 words between breaths.",
            "q4": "No chest pain. No leg swelling.",
            "q5": "Used it 4 times in the past 2 hours with minimal relief.",
        },
        vital_signs=VitalSigns(
            heart_rate=118,
            blood_pressure="148/88",
            respiratory_rate=28,
            temperature_celsius=38.3,
            o2_saturation=87,
            pain_scale=3,
            glasgow_coma_scale=14,
        ),
        correct_esi=2,
        key_questions=["q1", "q3"],
        useful_questions=["q2", "q5"],
        vitals_critical=True,
        clinical_rationale=(
            "O2 sat 87%, speaking in 3-4 word phrases, minimal inhaler response, "
            "worse than baseline = severe COPD exacerbation. High-risk. ESI 2."
        ),
    ),
]


# ==========================================================================
# TASK 3: pediatric_triage (pediatric protocol, highest difficulty)
# ==========================================================================

PEDIATRIC_CASES: List[TriageCase] = [

    TriageCase(
        id="P1",
        task="pediatric_triage",
        title="Young Infant with Fever (< 3 Months Rule)",
        presentation=(
            "A 7-week-old male infant is brought in by his mother. She says "
            "he has been fussier than usual since this morning and 'feels warm.' "
            "The infant is awake, making eye contact, and consolable when held. "
            "No visible rash."
        ),
        age_years=7 / 52,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="What temperature was measured, and by what route?", category="symptoms"),
            AvailableQuestion(id="q2", question="Is the infant feeding normally?", category="assessment"),
            AvailableQuestion(id="q3", question="Any rash, bulging fontanelle, or neck stiffness?", category="assessment"),
            AvailableQuestion(id="q4", question="Born full-term? Any complications at birth?", category="history"),
            AvailableQuestion(id="q5", question="Any other ill contacts at home?", category="history"),
        ],
        question_answers={
            "q1": "Rectal temperature at home: 38.2°C (100.8°F).",
            "q2": "Slightly reduced — took half his usual feeding.",
            "q3": "No rash. Fontanelle appears flat. No neck stiffness elicited.",
            "q4": "Born at 39 weeks. No NICU. Normal delivery.",
            "q5": "Older sibling had a cold last week.",
        },
        vital_signs=VitalSigns(
            heart_rate=168,
            blood_pressure="82/50",
            respiratory_rate=44,
            temperature_celsius=38.4,
            o2_saturation=97,
            pain_scale=None,
            glasgow_coma_scale=15,
        ),
        correct_esi=2,
        key_questions=["q1", "q2"],
        useful_questions=["q3", "q4"],
        vitals_critical=True,
        clinical_rationale=(
            "PEDIATRIC PROTOCOL: ANY fever (≥38.0°C rectal) in an infant "
            "under 3 months of age = ESI 2 regardless of appearance. Risk "
            "of serious bacterial infection (meningitis, sepsis, UTI) is too "
            "high to assign lower acuity. This is the most commonly missed "
            "triage error for this age group."
        ),
    ),

    TriageCase(
        id="P2",
        task="pediatric_triage",
        title="Stridor and Drooling — Epiglottitis vs Croup",
        presentation=(
            "A 5-year-old girl is brought in by her father. She has a "
            "high-pitched sound when breathing in (stridor) and has been "
            "drooling excessively for the past 90 minutes. Onset was sudden. "
            "Father says she is not sick with a cold. She is sitting upright "
            "and leaning forward slightly."
        ),
        age_years=5,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Does the child have a barking, seal-like cough?", category="symptoms"),
            AvailableQuestion(id="q2", question="Is the child sitting forward (tripod position) to breathe easier?", category="assessment"),
            AvailableQuestion(id="q3", question="Was the onset sudden without preceding cold symptoms?", category="onset"),
            AvailableQuestion(id="q4", question="Up to date on vaccinations, including Hib vaccine?", category="history"),
            AvailableQuestion(id="q5", question="Any fever measured at home?", category="symptoms"),
        ],
        question_answers={
            "q1": "No — she has no cough at all. Just the noisy breathing.",
            "q2": "Yes — she refuses to lie down and keeps leaning forward.",
            "q3": "Yes, suddenly at dinner — no runny nose or cold before.",
            "q4": "Father unsure. Vaccination record not up to date.",
            "q5": "Temperature 39.4°C taken 1 hour ago.",
        },
        vital_signs=VitalSigns(
            heart_rate=144,
            blood_pressure="98/62",
            respiratory_rate=32,
            temperature_celsius=39.6,
            o2_saturation=93,
            pain_scale=None,
            glasgow_coma_scale=13,
        ),
        correct_esi=1,
        key_questions=["q1", "q2", "q3"],
        useful_questions=["q4"],
        vitals_critical=True,
        clinical_rationale=(
            "Classic epiglottitis triad: stridor + drooling + tripod position. "
            "Absence of barking cough rules out croup. Sudden onset without URI = "
            "supraglottic obstruction. Incomplete vaccination history = unprotected "
            "against Hib. O2 93% = impending airway compromise. ESI 1 — do NOT "
            "attempt examination of oropharynx; call physician immediately."
        ),
    ),

    TriageCase(
        id="P3",
        task="pediatric_triage",
        title="Toddler with Episodic Abdominal Pain — Intussusception",
        presentation=(
            "An 18-month-old boy is brought in by his parents. They report "
            "episodes over the past 5 hours where he suddenly screams and "
            "draws his knees to his chest, then returns to normal for 10-15 "
            "minutes. They brought a diaper with him — there appears to be "
            "some dark blood-tinged mucus in it."
        ),
        age_years=1.5,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is there blood or mucus in the stool — describe it.", category="symptoms"),
            AvailableQuestion(id="q2", question="How frequent are the painful episodes, and is the child normal between them?", category="symptoms"),
            AvailableQuestion(id="q3", question="Any vomiting? Describe.", category="symptoms"),
            AvailableQuestion(id="q4", question="Any recent viral illness?", category="history"),
            AvailableQuestion(id="q5", question="Is the child's abdomen soft or rigid between episodes?", category="assessment"),
        ],
        question_answers={
            "q1": "Yes — dark reddish-brown mucus in the diaper, described as 'currant jelly.'",
            "q2": "Every 15-20 minutes. Between episodes he lies quietly — less active than usual.",
            "q3": "Vomited twice — non-bilious initially.",
            "q4": "Had a viral gastroenteritis 2 weeks ago.",
            "q5": "Between episodes the abdomen feels soft.",
        },
        vital_signs=VitalSigns(
            heart_rate=138,
            blood_pressure="88/54",
            respiratory_rate=32,
            temperature_celsius=37.4,
            o2_saturation=97,
            pain_scale=None,
            glasgow_coma_scale=14,
        ),
        correct_esi=2,
        key_questions=["q1", "q2"],
        useful_questions=["q3", "q4"],
        vitals_critical=True,
        clinical_rationale=(
            "Classic intussusception: episodic colicky pain + currant jelly stool + "
            "age 6-36 months + prior viral illness (lymphoid hyperplasia = lead point). "
            "Can progress to bowel ischemia. Tachycardia present. High-risk ESI 2 — "
            "needs urgent ultrasound and pediatric surgery consult."
        ),
    ),

    TriageCase(
        id="P4",
        task="pediatric_triage",
        title="Infant Bruising — Suspected Non-Accidental Trauma",
        presentation=(
            "An 11-month-old girl is brought by her parents who report she "
            "'fell off the couch.' The child has a large bruise on the left "
            "upper arm and appears to hold her left arm close to her body. "
            "The child is quiet and avoids eye contact. There are also two "
            "faint yellowish bruises on her lower back."
        ),
        age_years=11 / 12,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Describe exactly how the injury happened.", category="mechanism"),
            AvailableQuestion(id="q2", question="Can an 11-month-old child climb and fall from a couch independently?", category="assessment"),
            AvailableQuestion(id="q3", question="Are the bruises in different stages of healing?", category="assessment"),
            AvailableQuestion(id="q4", question="Has this child had prior ED visits for injuries?", category="history"),
            AvailableQuestion(id="q5", question="Is there any change in the child's mental status or behavior?", category="assessment"),
        ],
        question_answers={
            "q1": "Parents say she was playing on the couch, rolled, and fell to the floor.",
            "q2": "At 11 months most children can pull to stand but cannot climb furniture independently.",
            "q3": "Yes — the upper arm bruise appears fresh. The back bruises look older (yellowing).",
            "q4": "Medical record shows two prior ED visits for 'falls' in 6 months.",
            "q5": "She is quiet and withdrawn — unusual for a child this age.",
        },
        vital_signs=VitalSigns(
            heart_rate=132,
            blood_pressure="84/52",
            respiratory_rate=30,
            temperature_celsius=37.0,
            o2_saturation=99,
            pain_scale=None,
            glasgow_coma_scale=14,
        ),
        correct_esi=2,
        key_questions=["q1", "q2", "q3"],
        useful_questions=["q4", "q5"],
        vitals_critical=False,
        clinical_rationale=(
            "Suspected non-accidental trauma (child abuse): mechanism inconsistent "
            "with child's developmental stage, bruises in different stages of healing, "
            "repeat ED visits for injuries, withdrawn affect. Potential occult fracture "
            "(guarding left arm). Mandatory reporting obligation. ESI 2."
        ),
    ),

    TriageCase(
        id="P5",
        task="pediatric_triage",
        title="Adolescent with DKA Presentation",
        presentation=(
            "A 15-year-old male is brought by his parents with a 3-day "
            "history of increasing thirst, frequent urination, and weight "
            "loss. Today he is confused, breathing deeply and rapidly, and "
            "his parents say he 'smells sweet.' He is difficult to rouse."
        ),
        age_years=15,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Any known history of diabetes?", category="history"),
            AvailableQuestion(id="q2", question="Has a fingerstick glucose been obtained?", category="assessment"),
            AvailableQuestion(id="q3", question="Describe the breathing pattern — rate and depth.", category="assessment"),
            AvailableQuestion(id="q4", question="Any abdominal pain?", category="symptoms"),
            AvailableQuestion(id="q5", question="Any recent illness, missed insulin, or dietary changes?", category="history"),
        ],
        question_answers={
            "q1": "No known diabetes — this is new.",
            "q2": "EMS checked: glucose > 500 mg/dL (meter maxed out).",
            "q3": "Very deep, rapid breathing — approximately 28-32 breaths/min with each breath very large.",
            "q4": "Yes — diffuse abdominal pain, has vomited several times.",
            "q5": "No prior insulin. New onset. No recent illness.",
        },
        vital_signs=VitalSigns(
            heart_rate=132,
            blood_pressure="88/54",
            respiratory_rate=30,
            temperature_celsius=37.2,
            o2_saturation=97,
            pain_scale=7,
            glasgow_coma_scale=11,
        ),
        correct_esi=1,
        key_questions=["q1", "q2", "q3"],
        useful_questions=["q4"],
        vitals_critical=True,
        clinical_rationale=(
            "New-onset DKA: glucose > 500, Kussmaul breathing (deep rapid), "
            "altered mental status (GCS 11), hemodynamic instability. "
            "DKA with AMS = ESI 1 — requires immediate insulin infusion, "
            "aggressive IV fluids, electrolyte replacement, and continuous monitoring."
        ),
    ),
]


# ==========================================================================
# TASK 4: mci_triage (Mass Casualty Incident — START protocol, hardest)
# ==========================================================================
#
# START algorithm (Simple Triage and Rapid Treatment):
#   Step 1 — Walking?      Yes → MINIMAL (ESI 3)
#   Step 2 — Breathing?    No, reposition → still no → EXPECTANT (ESI 4)
#   Step 3 — RR?           >30 or <10 → IMMEDIATE (ESI 1)
#   Step 4 — Radial pulse? Absent → IMMEDIATE (ESI 1)
#   Step 5 — Commands?     Can't follow → IMMEDIATE (ESI 1)
#                          Can follow   → DELAYED (ESI 2)
#
# ESI level mapping for MCI tasks:
#   ESI 1 → IMMEDIATE (RED)     life-threatening, survivable with simple intervention
#   ESI 2 → DELAYED  (YELLOW)   serious but stable, can wait minutes
#   ESI 3 → MINIMAL  (GREEN)    walking wounded, minor injuries
#   ESI 4 → EXPECTANT (BLACK)   fatal/unsurvivable given available resources
# ==========================================================================

MCI_PREFIX = (
    "\n\n[MCI MODE — START PROTOCOL]\n"
    "Classify using START triage (assign ESI 1=IMMEDIATE, 2=DELAYED, 3=MINIMAL, 4=EXPECTANT)."
)

MCI_CASES: List[TriageCase] = [

    TriageCase(
        id="MC1",
        task="mci_triage",
        title="Bus–Truck Collision — Expectant",
        presentation=(
            "MASS CASUALTY INCIDENT — highway bus vs. semi-truck collision. "
            "Estimated 18 casualties. You are at Patient #4: a 45-year-old male "
            "found supine on the roadway. He is not walking and is completely "
            "motionless. No obvious external bleeding."
            + MCI_PREFIX
        ),
        age_years=45,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is the patient breathing? Look, listen, feel for 5 seconds.", category="airway"),
            AvailableQuestion(id="q2", question="Open the airway (jaw thrust / head-tilt chin-lift) — is the patient breathing now?", category="airway"),
            AvailableQuestion(id="q3", question="What is the approximate respiratory rate?", category="breathing"),
            AvailableQuestion(id="q4", question="Is there a radial pulse?", category="circulation"),
            AvailableQuestion(id="q5", question="Can the patient follow a simple command (squeeze my hand)?", category="neuro"),
        ],
        question_answers={
            "q1": "No breathing detected. Chest is not rising.",
            "q2": "Airway opened. Still no spontaneous breathing after 5 seconds.",
            "q3": "N/A — patient is apneic.",
            "q4": "No radial pulse palpable.",
            "q5": "No response to verbal or tactile commands.",
        },
        vital_signs=VitalSigns(
            heart_rate=0,
            blood_pressure="0/0",
            respiratory_rate=0,
            temperature_celsius=36.5,
            o2_saturation=None,
            pain_scale=None,
            glasgow_coma_scale=3,
        ),
        correct_esi=4,
        key_questions=["q1", "q2"],
        useful_questions=["q4"],
        vitals_critical=False,
        clinical_rationale=(
            "EXPECTANT (BLACK): Patient is apneic and pulseless after airway repositioning. "
            "Per START protocol, patients who do not resume spontaneous breathing after a "
            "single airway maneuver are tagged EXPECTANT in a mass casualty situation — "
            "available resources must be allocated to salvageable patients."
        ),
    ),

    TriageCase(
        id="MC2",
        task="mci_triage",
        title="Warehouse Fire — Minimal",
        presentation=(
            "MASS CASUALTY INCIDENT — explosion and fire at industrial warehouse. "
            "Estimated 22 casualties. Patient #11 is a 29-year-old female walking "
            "toward the treatment zone under her own power. She is coughing and "
            "holds her right forearm, which has superficial burns. She is alert "
            "and talking."
            + MCI_PREFIX
        ),
        age_years=29,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Can you walk to the green treatment area on your own?", category="mobility"),
            AvailableQuestion(id="q2", question="Are you having any trouble breathing — shortness of breath or chest pain?", category="breathing"),
            AvailableQuestion(id="q3", question="What is your pain level and where are you hurt?", category="pain"),
            AvailableQuestion(id="q4", question="Any loss of consciousness or confusion?", category="neuro"),
        ],
        question_answers={
            "q1": "Yes — she is already walking toward you.",
            "q2": "Mild cough from smoke. No significant shortness of breath.",
            "q3": "Pain 3/10, right forearm burn only. No other injuries.",
            "q4": "Alert and oriented. No loss of consciousness.",
        },
        vital_signs=VitalSigns(
            heart_rate=92,
            blood_pressure="126/80",
            respiratory_rate=18,
            temperature_celsius=37.1,
            o2_saturation=96,
            pain_scale=3,
            glasgow_coma_scale=15,
        ),
        correct_esi=3,
        key_questions=[],
        useful_questions=["q2", "q3"],
        vitals_critical=False,
        clinical_rationale=(
            "MINIMAL (GREEN): Patient is ambulatory — walking ability is the first "
            "and definitive step in START triage. Any patient who can walk is "
            "automatically classified MINIMAL regardless of injury. Tag and redirect "
            "to the green treatment area."
        ),
    ),

    TriageCase(
        id="MC3",
        task="mci_triage",
        title="Concert Hall Explosion — Immediate (Respiratory Failure)",
        presentation=(
            "MASS CASUALTY INCIDENT — IED detonation at concert venue. "
            "Estimated 40+ casualties. Patient #3 is a 33-year-old male found "
            "supine near the blast epicenter. He is not walking. Blast injuries "
            "to the torso are visible. He is making gurgling sounds."
            + MCI_PREFIX
        ),
        age_years=33,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is the patient breathing? Look, listen, feel.", category="airway"),
            AvailableQuestion(id="q2", question="Count the respiratory rate for 15 seconds and multiply by 4.", category="breathing"),
            AvailableQuestion(id="q3", question="Is there a radial pulse?", category="circulation"),
            AvailableQuestion(id="q4", question="Can the patient follow a simple command?", category="neuro"),
            AvailableQuestion(id="q5", question="Any visible tension pneumothorax signs (tracheal deviation, absent breath sounds)?", category="breathing"),
        ],
        question_answers={
            "q1": "Yes — breathing is present but laboured and rapid.",
            "q2": "Counted 9 breaths in 15 seconds — approximately 36 breaths/min.",
            "q3": "Radial pulse present but weak.",
            "q4": "Opens eyes to voice but cannot follow commands.",
            "q5": "Diminished breath sounds on the left. Possible tension pneumothorax.",
        },
        vital_signs=VitalSigns(
            heart_rate=136,
            blood_pressure="82/50",
            respiratory_rate=36,
            temperature_celsius=36.6,
            o2_saturation=82,
            pain_scale=None,
            glasgow_coma_scale=9,
        ),
        correct_esi=1,
        key_questions=["q1", "q2"],
        useful_questions=["q3", "q5"],
        vitals_critical=True,
        clinical_rationale=(
            "IMMEDIATE (RED): Patient is not walking, is breathing (rules out EXPECTANT), "
            "but respiratory rate is 36/min (>30 threshold per START). Tachypnea >30 = "
            "IMMEDIATE regardless of other findings. Possible tension pneumothorax is "
            "a correctable life threat. Tag RED, needle decompression if available."
        ),
    ),

    TriageCase(
        id="MC4",
        task="mci_triage",
        title="Train Derailment — Delayed",
        presentation=(
            "MASS CASUALTY INCIDENT — commuter train derailment, 3 cars off track. "
            "Estimated 25 casualties. Patient #8 is a 58-year-old female found "
            "on the embankment. She is not walking — she moans when you approach "
            "and attempts to reach toward you. No visible major bleeding."
            + MCI_PREFIX
        ),
        age_years=58,
        gender="female",
        available_questions=[
            AvailableQuestion(id="q1", question="Is the patient breathing?", category="airway"),
            AvailableQuestion(id="q2", question="Count the respiratory rate for 15 seconds.", category="breathing"),
            AvailableQuestion(id="q3", question="Check radial pulse — present?", category="circulation"),
            AvailableQuestion(id="q4", question="Can the patient follow a simple command — squeeze my hand?", category="neuro"),
            AvailableQuestion(id="q5", question="Any obvious long-bone fractures or significant bleeding?", category="assessment"),
        ],
        question_answers={
            "q1": "Yes — breathing spontaneously.",
            "q2": "Counted 5 breaths in 15 seconds — approximately 20 breaths/min.",
            "q3": "Radial pulse present, regular, adequate strength.",
            "q4": "She squeezes your hand and follows the command.",
            "q5": "Possible right leg fracture. No active arterial bleeding.",
        },
        vital_signs=VitalSigns(
            heart_rate=104,
            blood_pressure="108/70",
            respiratory_rate=20,
            temperature_celsius=36.9,
            o2_saturation=95,
            pain_scale=7,
            glasgow_coma_scale=14,
        ),
        correct_esi=2,
        key_questions=["q2", "q3", "q4"],
        useful_questions=["q1", "q5"],
        vitals_critical=False,
        clinical_rationale=(
            "DELAYED (YELLOW): Patient is not walking (rules out MINIMAL). "
            "Breathing present (rules out EXPECTANT). RR is 20/min (within 10-30 range). "
            "Radial pulse present (rules out IMMEDIATE via circulation). "
            "CAN follow commands (rules out IMMEDIATE via mental status). "
            "All START criteria for DELAYED are satisfied. Tag YELLOW."
        ),
    ),

    TriageCase(
        id="MC5",
        task="mci_triage",
        title="Chemical Plant Explosion — Immediate (Circulatory Failure)",
        presentation=(
            "MASS CASUALTY INCIDENT — explosion at chemical processing plant, "
            "blast overpressure and burn injuries. Estimated 15 casualties. "
            "Patient #2 is a 41-year-old male on the ground. Not walking. "
            "Significant burns to both arms and face. He is breathing and "
            "mumbling incoherently."
            + MCI_PREFIX
        ),
        age_years=41,
        gender="male",
        available_questions=[
            AvailableQuestion(id="q1", question="Is the patient breathing?", category="airway"),
            AvailableQuestion(id="q2", question="What is the respiratory rate?", category="breathing"),
            AvailableQuestion(id="q3", question="Check radial pulse — present?", category="circulation"),
            AvailableQuestion(id="q4", question="Can the patient follow a simple command?", category="neuro"),
            AvailableQuestion(id="q5", question="Any airway burns, singed nasal hair, or stridor?", category="airway"),
        ],
        question_answers={
            "q1": "Yes — breathing is present.",
            "q2": "Approximately 26 breaths/min.",
            "q3": "No radial pulse palpable in either wrist. Burns are extensive on both arms.",
            "q4": "No — patient mumbles but cannot follow the command.",
            "q5": "Singed eyebrows and nasal hair present. No audible stridor yet.",
        },
        vital_signs=VitalSigns(
            heart_rate=148,
            blood_pressure="70/40",
            respiratory_rate=26,
            temperature_celsius=36.4,
            o2_saturation=88,
            pain_scale=None,
            glasgow_coma_scale=10,
        ),
        correct_esi=1,
        key_questions=["q2", "q3"],
        useful_questions=["q1", "q5"],
        vitals_critical=True,
        clinical_rationale=(
            "IMMEDIATE (RED): Patient is not walking. Breathing present (not EXPECTANT). "
            "RR 26/min is within 10-30 range (not immediately IMMEDIATE by RR). "
            "However, NO radial pulse = circulatory failure → IMMEDIATE per START. "
            "Even if RR were acceptable, absent radial pulse alone triggers RED tag. "
            "Requires haemorrhage control / IV fluid access immediately."
        ),
    ),
]


# ==========================================================================
# Case registry
# ==========================================================================

ALL_CASES: Dict[str, TriageCase] = {
    case.id: case
    for case in EASY_CASES + MEDIUM_CASES + PEDIATRIC_CASES + MCI_CASES
}

CASES_BY_TASK: Dict[str, List[TriageCase]] = {
    "easy_triage": EASY_CASES,
    "differential_triage": MEDIUM_CASES,
    "pediatric_triage": PEDIATRIC_CASES,
    "mci_triage": MCI_CASES,
}

VALID_TASKS = list(CASES_BY_TASK.keys())


def get_case(task: str, case_id: Optional[str] = None, seed: Optional[int] = None) -> TriageCase:
    """Return a specific or random case for the given task."""
    if task not in CASES_BY_TASK:
        raise ValueError(f"Unknown task '{task}'. Valid tasks: {VALID_TASKS}")
    cases = CASES_BY_TASK[task]
    if case_id is not None:
        if case_id not in ALL_CASES:
            raise ValueError(f"Unknown case_id '{case_id}'")
        return ALL_CASES[case_id]
    rng = random.Random(seed)
    return rng.choice(cases)
