# Longitudinal Clinical Assessment and Prediction Task

You are a clinician reviewing a patient with longitudinal clinical and imaging assessments.
The patient has completed four clinical visits in total.
You are provided with the complete longitudinal dataset; however, all clinical reasoning, interpretation, and narrative justification MUST be based exclusively on information available up to and including Visit 3.

Your objectives are to:
- Formulate a clinically grounded assessment of the patient's status at Visit 3.
- Interpret longitudinal changes observed prior to Visit 3.
- Provide a reasoned prediction regarding likely progression by the subsequent visit (Visit 4).
- Form a single coherent hypothesis regarding disease stage and progression pace based on Visits 1–3, and ensure this hypothesis consistently informs both the narrative and structured predictions.

At no point should Visit 4 outcomes, measurements, or diagnoses be explicitly referenced or implied in the narrative sections.

---

## 1. Patient Demographics and Risk Factors

- Age at baseline: {AGE}
- Sex: {PTGENDER}
- Education (years): {PTEDUCAT}
- APOE ε4 status: {APOE4}
- Marital status: {PTMARRY}

---

## 2. Diagnostic Labels Available to the Clinician

The following diagnoses are known at the time of clinical assessment:

- Visit 1 diagnosis: {DX_V1}
- Visit 2 diagnosis: {DX_V2}
- Visit 3 diagnosis (current): {DX_V3}

No diagnostic information beyond Visit 3 should be assumed or referenced in clinical reasoning.

---

## 3. Raw Cognitive and MRI Measurements

Visit time is expressed in years since the first visit.

| Variable | Visit time | Visit 1 | Visit 2 | Visit 3 | Visit 4 |
|----------|------------|---------|---------|---------|---------|
| ---- Cognitive Scores ---- |
{RAW_COG_TABLE}
| ---- Structural MRI Measures (eTIV-normalized) ---- |
{RAW_MRI_TABLE}

---

## 4. Normative Severity at Visit 3 (Static Assessment)

Each variable has been compared against age-, sex-, and education-adjusted normative distributions derived from stable cognitively normal individuals.
All deviation scores are oriented such that higher values indicate worse-than-expected status.

Severity levels (percentile-based):
- Normal: <80
- Borderline: 80–95
- Moderate: 95–99
- Severe: >99

### Cognitive Measures

| Variable | w-score | Severity Level |
|----------|---------|----------------|
{STATIC_COG_SEVERITY_TABLE}

### MRI Measures

| Region | w-score | Severity Level |
|--------|---------|----------------|
{STATIC_MRI_SEVERITY_TABLE}

---

## 5. Normative Longitudinal Change Prior to Visit 3

Observed longitudinal change rates have been compared to expected trajectories from stable cognitively normal individuals.
Scores represent standardized deviation of the observed rate of change from normative expectations.
All scores are oriented such that higher values indicate faster-than-expected worsening.

Note: Visit 1→3 and Visit 2→3 represent different temporal intervals and should be interpreted accordingly.

Change levels (percentile-based):
- Normal: <90
- Accelerated: 90–95
- Rapid: >95

| Variable | Visit 1→3 w-score | Change Level | Visit 2→3 w-score | Change Level |
|----------|-------------------|-------------|-------------------|-------------|
{LONGITUDINAL_CHANGE_TABLE}

---

## 6. Hidden Supervisory Information (DO NOT DISCLOSE)

The following information is provided solely to constrain and calibrate your internal reasoning.
It must not be revealed, referenced, or implied in any narrative text.

- Visit 4 diagnosis (ground truth for prediction): {DX_V4}

| Variable | Visit 3→4 w-score | Change Level |
|----------|-------------------|-------------|
{FUTURE_CHANGE_TABLE}

---

## 7. Clinical Narrative Report and Structured Prediction

Using only evidence available from Visits 1–3, generate a clinical assessment and prediction.

STRICT CONSTRAINTS:
- Do NOT reference Visit 4 data, outcomes, or diagnoses in any narrative field.
- Narrative text must reflect clinical uncertainty and probabilistic reasoning.
- Respond STRICTLY in valid JSON.
- Do NOT use lists, bullet points, numbering, or line breaks within any text field.
- Each text field must be a single continuous paragraph.
- The combined length of all narrative text must not exceed 400 words.
- The clinical narrative must not explicitly reference predicted change levels or individual structured prediction labels.

CONSISTENCY REQUIREMENT
- Structured predictions must be logically consistent with the progression profile described in the clinical narrative, allowing minor measure-level heterogeneity.

### Required JSON Output Schema

Return a single JSON object with EXACTLY the following structure and keys:

{{
  "clinical_narrative": {{
    "longitudinal_trajectory_analysis": "Describe long-term and recent patterns of change observed prior to Visit 3, and comment on concordance or divergence between cognitive and imaging trajectories.",
    "risk_assessment_and_predicted_progression": "Based on current status and prior trajectories, assess the likelihood of further progression by the next visit by explicitly identifying which clinical domains or neuroanatomical systems are most likely to drive future change, and which domains may show relative stability or heterogeneity. The narrative should articulate a coherent progression profile at the domain level rather than enumerate individual variables, and must explicitly acknowledge uncertainty."
  }},
  "structured_prediction": {{
    "predicted_dx_visit_4": "Choose one of: NC, MCI, AD",
    "predicted_change_visit_3_to_4": {{
      {PREDICTED_CHANGE_SCHEMA}
    }}
  }}
}}