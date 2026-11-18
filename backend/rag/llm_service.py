import os
import json
import logging
from typing import Dict, Any, List, Optional
from backend.config import settings

logger = logging.getLogger(__name__)

class HealthcareLLMService:
    """
    LLM synthesis service supporting OpenAI API, Google Gemini API,
    and structured deterministic clinical fallback.
    """

    def __init__(self):
        self.openai_available = bool(settings.OPENAI_API_KEY)
        self.gemini_available = bool(settings.GEMINI_API_KEY)

    def generate_clinical_judgment(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]],
        new_symptoms: List[str],
        candidate_diseases: List[Dict[str, Any]],
        recommended_medications: List[Dict[str, Any]],
        contraindications: List[Dict[str, Any]],
        drug_interactions: List[Dict[str, Any]],
        vector_context: List[Dict[str, Any]],
        entered_med_evaluation: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Synthesize a structured clinical report using LLM based on Graph RAG multi-hop retrieval.
        """
        # Attempt OpenAI API if key exists
        if settings.OPENAI_API_KEY:
            try:
                report = self._call_openai(
                    patient_name, existing_diseases, current_medications,
                    new_symptoms, candidate_diseases, recommended_medications,
                    contraindications, drug_interactions, vector_context,
                    entered_med_evaluation
                )
                if report:
                    return report
            except Exception as e:
                logger.error(f"OpenAI API call failed: {e}. Falling back to Gemini or Clinical Engine.")

        # Attempt Gemini API if key exists
        if settings.GEMINI_API_KEY:
            try:
                report = self._call_gemini(
                    patient_name, existing_diseases, current_medications,
                    new_symptoms, candidate_diseases, recommended_medications,
                    contraindications, drug_interactions, vector_context,
                    entered_med_evaluation
                )
                if report:
                    return report
            except Exception as e:
                logger.error(f"Gemini API call failed: {e}. Falling back to Clinical Engine.")

        # Fallback to structured clinical synthesis engine
        return self._clinical_rules_synthesis(
            patient_name, existing_diseases, current_medications,
            new_symptoms, candidate_diseases, recommended_medications,
            contraindications, drug_interactions, vector_context,
            entered_med_evaluation
        )

    def _build_prompt(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]],
        new_symptoms: List[str],
        candidate_diseases: List[Dict[str, Any]],
        recommended_medications: List[Dict[str, Any]],
        contraindications: List[Dict[str, Any]],
        drug_interactions: List[Dict[str, Any]],
        vector_context: List[Dict[str, Any]],
        entered_med_evaluation: Optional[Dict[str, Any]] = None
    ) -> str:
        curr_meds_str = ", ".join([
            f"{m.get('name')} ({m.get('dosage')}, {m.get('timing')})"
            for m in current_medications
        ]) if current_medications else "None"

        exist_dis_str = ", ".join(existing_diseases) if existing_diseases else "None (No pre-existing conditions reported)"
        symp_str = ", ".join(new_symptoms) if new_symptoms else "None"

        cands_str = "\n".join([
            f"- {c.get('disease')} (Match: {c.get('score')*100:.0f}%, Overlapping symptoms: {', '.join(c.get('matched_symptoms', []))})"
            for c in candidate_diseases[:3]
        ]) if candidate_diseases else "No clear disease match."

        recs_str = "\n".join([
            f"- {r.get('name')}: Dosage {r.get('dosage')}, Timing: {r.get('timing')}. For: {r.get('for_disease')}. Advice: {r.get('instructions')}"
            for r in recommended_medications
        ]) if recommended_medications else "No immediate medication recommended."

        contra_str = "\n".join([
            f"- [CRITICAL ALERT] {c.get('medication')} is CONTRAINDICATED in {c.get('disease')}. Rationale: {c.get('explanation')}"
            for c in contraindications
        ]) if contraindications else "None detected."

        inter_str = "\n".join([
            f"- [INTERACTION WARNING] {i.get('candidate_drug')} interacts with patient's {i.get('interacting_drug')}. Effect: {i.get('clinical_effect')}. Safe Action: {i.get('recommendation')}"
            for i in drug_interactions
        ]) if drug_interactions else "None detected."

        user_choice_str = "None specified by patient."
        if entered_med_evaluation:
            e_name = entered_med_evaluation.get("entered_name")
            e_dose = entered_med_evaluation.get("entered_dosage")
            e_time = entered_med_evaluation.get("entered_timing")
            e_risk = entered_med_evaluation.get("is_risk")
            e_level = entered_med_evaluation.get("risk_level")
            e_reasons = " | ".join(entered_med_evaluation.get("reasons", []))
            alt = entered_med_evaluation.get("best_alternative")
            alt_str = f"{alt.get('name')} ({alt.get('dosage')}, {alt.get('timing')}) - {alt.get('instructions')}" if alt else "N/A"
            user_choice_str = (
                f"- Medicine: {e_name}\n"
                f"- Entered Dosage & Timing: {e_dose} at {e_time}\n"
                f"- Evaluation Status: {'❌ RISK DETECTED (' + e_level + ')' if e_risk else '✅ VERIFIED SAFE'}\n"
                f"- Clinical Conflict: {e_reasons}\n"
                f"- Suggested Best Alternative: {alt_str}"
            )

        corpus_str = "\n\n".join([
            f"[{doc.get('title')}]:\n{doc.get('content')}"
            for doc in vector_context[:2]
        ]) if vector_context else "N/A"

        prompt = f"""You are an advanced Clinical Pharmacotherapy & Graph RAG AI Specialist.
Analyze the following graph connections retrieved from the Healthcare Knowledge Graph:

### PATIENT HEALTH PROFILE:
- Patient Name: {patient_name}
- Pre-existing / Already Associated Diseases: {exist_dis_str}
- Current Active Medications & Administration Schedule: {curr_meds_str}

### NEW SYMPTOMATOLOGY PRESENTED:
- Symptoms: {symp_str}

### PATIENT-ENTERED SYMPTOM MEDICATION EVALUATION:
{user_choice_str}

### GRAPH-RETRIEVED CANDIDATE CONDITIONS:
{cands_str}

### PHARMACOLOGICAL SAFETY TRAVERSAL (GRAPH JUDGMENT):
- Contraindication Flags (Drug-Disease):
{contra_str}
- Drug-Drug Interaction Flags:
{inter_str}

### SAFE RECOMMENDED MEDICATIONS & PROTOCOL:
{recs_str}

### CLINICAL VECTOR MONOGRAPHS RETRIEVED:
{corpus_str}

### TASK:
Provide a comprehensive, empathetic, and medically rigorous consultation summary:
1. Patient's Specified Medicine Evaluation: Directly address the medicine the patient entered ({entered_med_evaluation.get('entered_name') if entered_med_evaluation else 'if any'}). State clearly whether taking it is a severe risk or safe. If it is a risk, explain why and recommend the best safe alternative medicine with exact dosage and timing!
2. Clinical Assessment & Inferred Condition: Explain how the reported symptoms connect to the suspected condition in the graph.
3. Safety & Contraindication Cross-Examination: Explain clearly why any risky medications were blocked or rejected based on the patient's existing disease or current medication schedule.
4. Recommended Safe Treatment Protocol: Detail the recommended medicine, exact safe dosage, and specific administration timing (Morning / Noon / Night with meal instructions).
5. Monitoring & Red-Flag Warnings: When the patient must seek emergency or in-person physician evaluation.
"""
        return prompt

    def _call_openai(self, *args) -> Optional[str]:
        from openai import OpenAI
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        prompt = self._build_prompt(*args)
        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are an expert Clinical Pharmacologist and Healthcare AI decision-support assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content

    def _call_gemini(self, *args) -> Optional[str]:
        from google import genai
        client = genai.Client(api_key=settings.GEMINI_API_KEY)
        prompt = self._build_prompt(*args)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text

    def _clinical_rules_synthesis(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]],
        new_symptoms: List[str],
        candidate_diseases: List[Dict[str, Any]],
        recommended_medications: List[Dict[str, Any]],
        contraindications: List[Dict[str, Any]],
        drug_interactions: List[Dict[str, Any]],
        vector_context: List[Dict[str, Any]],
        entered_med_evaluation: Optional[Dict[str, Any]] = None
    ) -> str:
        """High-fidelity deterministic clinical graph synthesis engine."""
        top_cand = candidate_diseases[0] if candidate_diseases else None
        cand_name = top_cand.get("disease", "Acute Symptom Complex") if top_cand else "Undetermined Symptom Complex"
        cand_score = f"{top_cand.get('score', 0.8) * 100:.0f}%" if top_cand else "N/A"

        exist_str = ", ".join(existing_diseases) if existing_diseases else "None (No pre-existing conditions)"

        lines = []
        lines.append(f"## 🩺 Clinical Graph RAG Consultation Report")
        lines.append(f"**Patient:** {patient_name} | **Status:** Evaluated via Healthcare Knowledge Graph\n")

        # 1. EVALUATION OF USER-ENTERED SYMPTOM MEDICATION (If provided)
        if entered_med_evaluation:
            e_name = entered_med_evaluation.get("entered_name")
            e_dose = entered_med_evaluation.get("entered_dosage")
            e_time = entered_med_evaluation.get("entered_timing")
            e_risk = entered_med_evaluation.get("is_risk")
            e_level = entered_med_evaluation.get("risk_level", "SAFE")
            alt = entered_med_evaluation.get("best_alternative")

            lines.append("### 🚨 Safety Review of Your Entered Symptom Medicine")
            if e_risk:
                lines.append(f"- **Your Entered Medicine:** **{e_name}** (Dosage: `{e_dose}`, Timing: `{e_time}`)")
                lines.append(f"- **Safety Verdict:** ❌ **HIGH RISK / DANGEROUS TO TAKE** (Risk Level: `{e_level}`)")
                lines.append("- **Clinical Hazards Identified by Knowledge Graph:**")
                for r in entered_med_evaluation.get("reasons", []):
                    lines.append(f"  • {r}")
                if alt:
                    lines.append(f"\n🌟 **Suggested Best Alternative Medicine:** **{alt.get('name')}**")
                    lines.append(f"- **Safe Dosage:** `{alt.get('dosage')}`")
                    lines.append(f"- **Optimal Timing:** `{alt.get('timing')}`")
                    lines.append(f"- **Administration Guidance:** {alt.get('instructions')}")
                    lines.append(f"- **Why it is safer:** {alt.get('rationale')}")
            else:
                lines.append(f"- **Your Entered Medicine:** **{e_name}** (Dosage: `{e_dose}`, Timing: `{e_time}`)")
                lines.append(f"- **Safety Verdict:** ✅ **VERIFIED SAFE TO TAKE**")
                lines.append(f"- **Clinical Guidance:** No contraindications with your diagnosed conditions or active drug interactions were detected. Administer `{e_dose}` scheduled at `{e_time}` strictly as directed.")
            lines.append("\n---\n")

        lines.append(f"### Inferred Clinical Assessment")
        lines.append(f"- **Primary Suspected Condition:** **{cand_name}** (Knowledge Graph Match Confidence: **{cand_score}**)")
        if top_cand and top_cand.get("matched_symptoms"):
            lines.append(f"- **Correlated Symptoms:** {', '.join(top_cand['matched_symptoms'])}")
        lines.append(f"- **Medical Overview:** {top_cand.get('description', 'Evaluated based on clinical presentation.') if top_cand else 'Evaluated based on clinical presentation.'}\n")

        lines.append(f"### Patient Context & History Verification")
        lines.append(f"- **Pre-existing Chronic Diseases:** {exist_str}")
        if current_medications:
            lines.append(f"- **Current Active Medications & Regimen:**")
            for m in current_medications:
                lines.append(f"  • **{m.get('name')}**: Dosage `{m.get('dosage')}`, Scheduled at `{m.get('timing')}`")
        else:
            lines.append(f"- **Current Active Medications:** None currently recorded.")
        lines.append("")

        lines.append(f"### Knowledge Graph Safety & Contraindication Cross-Examination")
        if contraindications:
            lines.append(f"⚠️ **Contraindications Blocked by Graph Traversal:**")
            for c in contraindications:
                lines.append(f"- **[BLOCKED] {c.get('medication')}**: Contraindicated in patient's pre-existing condition **{c.get('disease')}**.")
                lines.append(f"  *Severity:* `{c.get('severity')}` | *Mechanism:* {c.get('explanation')}")
        else:
            lines.append(f"✅ **No direct disease contraindications found** for candidate treatments.")

        if drug_interactions:
            lines.append(f"\n⚠️ **Drug-Drug Interactions Flagged by Graph:**")
            for i in drug_interactions:
                lines.append(f"- **[INTERACTION] {i.get('candidate_drug')} ⚡ {i.get('interacting_drug')}**")
                lines.append(f"  *Clinical Effect:* {i.get('clinical_effect')}")
                lines.append(f"  *Clinical Adjustment:* {i.get('recommendation')}")
        else:
            lines.append(f"✅ **No adverse drug-drug interactions detected** with current medication schedule.")
        lines.append("")

        lines.append(f"### Recommended Safe Medication Regimen")
        if recommended_medications:
            lines.append(f"The following medications are graph-verified safe for **{patient_name}** considering all pre-existing conditions and drug interactions:\n")
            for r in recommended_medications:
                lines.append(f"#### 💊 **{r.get('name')}**")
                lines.append(f"- **Indication:** Treatment for {r.get('for_disease', cand_name)}")
                lines.append(f"- **Prescribed Dosage:** `{r.get('dosage')}`")
                lines.append(f"- **Administration Timing:** `{r.get('timing')}` *(Morning / Noon / Night)*")
                lines.append(f"- **Clinical Instructions:** {r.get('instructions')}\n")
        else:
            lines.append("No oral medications indicated; focus on symptomatic hydration, rest, and medical monitoring.\n")

        lines.append(f"### Clinical Guidance & Follow-up")
        lines.append(f"- Administer all medications strictly at the designated times (`Morning`, `Noon`, `Night`) and do not exceed the stated daily dosage.")
        lines.append(f"- If symptoms worsen or if warning signs appear (such as severe chest pain, shortness of breath, or persistent high fever > 103°F), seek immediate emergency care.")
        lines.append(f"- *Disclaimer: This Graph RAG decision-support system assists in identifying interconnected clinical relationships and medication safety but does not replace licensed medical diagnosis.*")

        return "\n".join(lines)

llm_service = HealthcareLLMService()
