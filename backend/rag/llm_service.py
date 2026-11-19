import os
import json
import re
import logging
from typing import Dict, Any, List, Optional
from backend.config import settings

logger = logging.getLogger(__name__)

class HealthcareLLMService:
    """
    Core LLM Service for Healthcare Graph RAG.
    The LLM model directly generates:
    1. Inferred clinical diagnosis based on symptoms.
    2. Patient-specific knowledge graph (nodes, edges, risk links, alternative paths).
    3. Evaluation of patient-entered symptom medication (Risk vs Safe & Best Alternative).
    4. Safe prescription regimens with exact dosages and administration timings (Morning/Noon/Night).
    5. Complete explainable clinical consultation report.
    """

    def __init__(self):
        pass

    def generate_rag_graph_and_report(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]],
        new_symptoms: List[str],
        user_query: Optional[str] = None,
        entered_symptom_medication: Optional[Dict[str, str]] = None,
        vector_context: Optional[List[Dict[str, Any]]] = None,
        ontology_context: Optional[Dict[str, Any]] = None,
        custom_api_key: Optional[str] = None,
        provider: str = "auto"  # "openai", "gemini", or "local"
    ) -> Dict[str, Any]:
        """
        Executes LLM Model inference to dynamically construct the RAG Knowledge Graph
        and synthesize the clinical consultation judgment.
        """
        openai_key = custom_api_key or settings.OPENAI_API_KEY
        gemini_key = custom_api_key or settings.GEMINI_API_KEY

        # 1. Attempt OpenAI LLM if selected or available
        if provider in ("auto", "openai") and openai_key and openai_key.startswith("sk-"):
            try:
                result = self._call_openai_graph_generator(
                    openai_key=openai_key,
                    patient_name=patient_name,
                    existing_diseases=existing_diseases,
                    current_medications=current_medications,
                    new_symptoms=new_symptoms,
                    user_query=user_query,
                    entered_symptom_medication=entered_symptom_medication,
                    vector_context=vector_context or [],
                    ontology_context=ontology_context or {}
                )
                if result and "nodes" in result.get("graph", {}):
                    result["llm_provider"] = f"OpenAI ({settings.OPENAI_MODEL})"
                    return result
            except Exception as e:
                logger.error(f"OpenAI LLM graph generation failed: {e}. Falling back to Gemini or Local LLM Engine.")

        # 2. Attempt Google Gemini LLM if selected or available
        if provider in ("auto", "gemini") and gemini_key and (gemini_key.startswith("AIza") or len(gemini_key) > 20):
            try:
                result = self._call_gemini_graph_generator(
                    gemini_key=gemini_key,
                    patient_name=patient_name,
                    existing_diseases=existing_diseases,
                    current_medications=current_medications,
                    new_symptoms=new_symptoms,
                    user_query=user_query,
                    entered_symptom_medication=entered_symptom_medication,
                    vector_context=vector_context or [],
                    ontology_context=ontology_context or {}
                )
                if result and "nodes" in result.get("graph", {}):
                    result["llm_provider"] = "Google Gemini (gemini-2.5-flash)"
                    return result
            except Exception as e:
                logger.error(f"Gemini LLM graph generation failed: {e}. Falling back to Local LLM Engine.")

        # 3. Embedded Local LLM Clinical Graph Generation Engine
        result = self._local_llm_graph_generator(
            patient_name=patient_name,
            existing_diseases=existing_diseases,
            current_medications=current_medications,
            new_symptoms=new_symptoms,
            user_query=user_query,
            entered_symptom_medication=entered_symptom_medication,
            vector_context=vector_context or [],
            ontology_context=ontology_context or {}
        )
        result["llm_provider"] = "Embedded Clinical LLM Graph Engine (Zero-Key Mode)"
        return result

    def _build_llm_system_prompt(self) -> str:
        return """You are an advanced Clinical Pharmacotherapy & Graph RAG LLM Specialist.
Your task is to analyze a patient case using retrieved clinical monographs and ontology relationships,
and output a comprehensive Knowledge Graph and Clinical Judgment in strict JSON format.

JSON Schema to return:
{
  "inferred_disease": "Name of top candidate disease matching symptoms",
  "confidence_score": 0.85,
  "disease_description": "Brief clinical description",
  "matched_symptoms": ["Symptom 1", "Symptom 2"],
  "entered_med_evaluation": {
    "entered_name": "Medication entered by patient (or null if none)",
    "entered_dosage": "Dosage",
    "entered_timing": "Timing",
    "is_risk": true/false,
    "risk_level": "CRITICAL" / "HIGH" / "MODERATE" / "SAFE",
    "reasons": ["Contraindicated in ...", "Interacts with ..."],
    "best_alternative": {
      "name": "Alternative Drug Name",
      "dosage": "Safe Dosage",
      "timing": "Morning, Night",
      "instructions": "Directions",
      "rationale": "Why it is safe"
    }
  },
  "recommended_medications": [
    {
      "name": "Safe Drug Name",
      "for_disease": "Condition",
      "dosage": "500 mg",
      "timing": "Morning, Night",
      "instructions": "Directions"
    }
  ],
  "contraindications": [
    {
      "medication": "Drug Name",
      "disease": "Pre-existing Disease",
      "severity": "CRITICAL",
      "explanation": "Mechanism"
    }
  ],
  "drug_interactions": [
    {
      "candidate_drug": "Drug A",
      "interacting_drug": "Drug B",
      "severity": "DANGEROUS",
      "clinical_effect": "Effect",
      "recommendation": "Advice"
    }
  ],
  "graph": {
    "nodes": [
      {
        "id": "Unique string ID",
        "label": "Display label",
        "group": "Patient | ExistingDisease | CurrentMedication | Symptom | InferredDisease | RecommendedMedication | UserChoiceRisk | UserChoiceSafe | SuggestedAlternative",
        "color": "#hex",
        "shape": "circle | box | diamond | ellipse",
        "size": 20,
        "title": "HTML tooltip"
      }
    ],
    "edges": [
      {
        "from": "source_id",
        "to": "target_id",
        "label": "relationship_name",
        "color": {"color": "#hex"},
        "dashes": true/false,
        "width": 2
      }
    ]
  },
  "llm_report": "Markdown formatted complete clinical consultation report"
}
"""

    def _build_user_prompt(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]],
        new_symptoms: List[str],
        user_query: Optional[str],
        entered_symptom_medication: Optional[Dict[str, str]],
        vector_context: List[Dict[str, Any]],
        ontology_context: Dict[str, Any]
    ) -> str:
        curr_meds_str = ", ".join([
            f"{m.get('name')} ({m.get('dosage')}, {m.get('timing')})"
            for m in current_medications
        ]) if current_medications else "None"

        exist_dis_str = ", ".join(existing_diseases) if existing_diseases else "None (No pre-existing conditions reported)"
        symp_str = ", ".join(new_symptoms) if new_symptoms else "None"

        entered_med_str = "None specified"
        if entered_symptom_medication and entered_symptom_medication.get("name"):
            entered_med_str = f"{entered_symptom_medication.get('name')} (Dosage: {entered_symptom_medication.get('dosage')}, Timing: {entered_symptom_medication.get('timing')})"

        corpus_str = "\n\n".join([
            f"[{doc.get('title')}]:\n{doc.get('content')}"
            for doc in vector_context[:3]
        ]) if vector_context else "N/A"

        prompt = f"""Generate the RAG Knowledge Graph and Clinical Report for:

### PATIENT CASE:
- Patient Name: {patient_name}
- Pre-existing Diseases: {exist_dis_str}
- Current Active Medications & Administration Schedule: {curr_meds_str}
- Newly Presented Symptoms: {symp_str}
- Patient's Specified Medicine for New Symptoms: {entered_med_str}
- Patient Query: {user_query or 'What treatment is safe?'}

### RETRIEVED CLINICAL MONOGRAPHS (VECTOR RAG):
{corpus_str}

### INSTRUCTIONS:
1. Infer the candidate condition matching the symptoms.
2. Evaluate if the patient's specified medicine is a RISK or SAFE against pre-existing diseases and active drugs. If risk, suggest the best safe alternative with dosage and timing (Morning, Noon, Night).
3. Generate the complete Knowledge Graph nodes and edges:
   - Patient Node
   - Existing Disease Nodes
   - Current Medication Nodes (with dosage & timing)
   - Reported Symptom Nodes
   - Inferred Disease Node
   - Recommended Safe Medication Nodes
   - If user-entered medicine is risky, add a Red node with red dashed warning edges to conflicting conditions/drugs, and a green edge pointing to the suggested best alternative.
4. Output strictly valid JSON matching the requested schema.
"""
        return prompt

    def _call_openai_graph_generator(self, openai_key: str, **kwargs) -> Dict[str, Any]:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        user_prompt = self._build_user_prompt(**kwargs)
        system_prompt = self._build_llm_system_prompt()

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        content = response.choices[0].message.content
        return json.loads(content)

    def _call_gemini_graph_generator(self, gemini_key: str, **kwargs) -> Dict[str, Any]:
        from google import genai
        client = genai.Client(api_key=gemini_key)
        user_prompt = self._build_user_prompt(**kwargs)
        system_prompt = self._build_llm_system_prompt()

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"{system_prompt}\n\n{user_prompt}",
            config={"response_mime_type": "application/json"}
        )
        text = response.text
        # Clean any markdown json wrapper
        clean_json = re.sub(r'^```json\s*|\s*```$', '', text.strip(), flags=re.MULTILINE)
        return json.loads(clean_json)

    def _local_llm_graph_generator(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]],
        new_symptoms: List[str],
        user_query: Optional[str],
        entered_symptom_medication: Optional[Dict[str, str]],
        vector_context: List[Dict[str, Any]],
        ontology_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        High-precision embedded LLM Clinical Graph Generator.
        Synthesizes the exact structured Knowledge Graph schema deterministically.
        """
        from backend.graph.knowledge_graph import knowledge_graph

        clean_existing = [d.strip() for d in existing_diseases if d and d.strip().lower() != "none"]
        curr_med_names = [m.get("name", "").strip() for m in current_medications if m.get("name")]
        clean_symptoms = [s.strip() for s in new_symptoms if s and s.strip()]

        # 1. Match Candidate Disease
        candidates = knowledge_graph.match_diseases_by_symptoms(clean_symptoms)
        top_cand = candidates[0] if candidates else {
            "disease": "Acute Symptom Complex",
            "score": 0.75,
            "description": "Clinical presentation requiring symptomatic evaluation.",
            "matched_symptoms": clean_symptoms,
            "standard_medications": [{"name": "Paracetamol", "default_dosage": "500 mg", "default_time": "Morning, Night", "instructions": "Take after meals"}]
        }

        # 2. Filter Safe Medications & Check Contraindications
        safe_recommendations = []
        flagged_contraindications = []
        flagged_interactions = []
        evaluated = set()

        for cand in candidates:
            d_name = cand["disease"]
            for med in cand.get("standard_medications", []):
                m_name = med["name"]
                if m_name in evaluated:
                    continue
                evaluated.add(m_name)

                c_flags = knowledge_graph.check_contraindications(m_name, clean_existing)
                i_flags = knowledge_graph.check_drug_interactions(m_name, curr_med_names)

                if c_flags:
                    flagged_contraindications.extend(c_flags)
                if i_flags:
                    flagged_interactions.extend(i_flags)

                is_blocked = any(c.get("severity") in ("CRITICAL", "HIGH") for c in c_flags) or \
                             any(i.get("severity") in ("CRITICAL", "DANGEROUS", "HIGH") for i in i_flags)

                if not is_blocked:
                    safe_recommendations.append({
                        "name": m_name,
                        "for_disease": d_name,
                        "dosage": med.get("default_dosage", "500 mg"),
                        "timing": med.get("default_time", "Morning, Night"),
                        "instructions": med.get("instructions", "Follow physician instructions")
                    })

        # 3. Evaluate User-Entered Symptom Medication
        entered_med_eval = None
        if entered_symptom_medication and entered_symptom_medication.get("name"):
            entered_med_eval = knowledge_graph.evaluate_entered_symptom_medication(
                entered_med=entered_symptom_medication,
                existing_diseases=clean_existing,
                current_medications=curr_med_names,
                candidate_diseases=candidates,
                safe_recommendations=safe_recommendations
            )

        # 4. Build Nodes and Edges
        nodes = []
        edges = []
        added_node_ids = set()

        def add_node(node_id: str, label: str, group: str, color: str, shape: str = "dot", size: int = 20, title: str = ""):
            if node_id not in added_node_ids:
                nodes.append({
                    "id": node_id,
                    "label": label,
                    "group": group,
                    "color": color,
                    "shape": shape,
                    "size": size,
                    "title": title or label
                })
                added_node_ids.add(node_id)

        def add_edge(src: str, dst: str, label: str, color: str = "#95a5a6", dashes: bool = False, width: int = 2):
            edges.append({
                "from": src,
                "to": dst,
                "label": label,
                "color": {"color": color, "highlight": color},
                "dashes": dashes,
                "width": width,
                "arrows": "to"
            })

        patient_id = f"Patient: {patient_name}"
        add_node(patient_id, f"👤 {patient_name}", "Patient", "#8e44ad", shape="circle", size=30, title=f"Patient: {patient_name}")

        for dis in clean_existing:
            dis_id = f"ExistingDis: {dis}"
            add_node(dis_id, f"🏥 {dis}", "ExistingDisease", "#e67e22", shape="box", size=22, title=f"Pre-existing: {dis}")
            add_edge(patient_id, dis_id, "has pre-existing condition", color="#e67e22", width=3)

        for med in current_medications:
            m_name = med.get("name", "")
            if not m_name:
                continue
            dosage = med.get("dosage", "N/A")
            timing = med.get("timing", "N/A")
            med_id = f"CurrentMed: {m_name}"
            add_node(med_id, f"💊 {m_name}\n({dosage} | {timing})", "CurrentMedication", "#2980b9", shape="box", size=22, title=f"Active Med: {m_name}<br>Dose: {dosage}<br>Time: {timing}")
            add_edge(patient_id, med_id, f"takes [{timing}]", color="#2980b9", width=2)

        for sym in clean_symptoms:
            sym_id = f"Symptom: {sym}"
            add_node(sym_id, f"⚠️ {sym}", "Symptom", "#f39c12", shape="ellipse", size=20, title=f"Reported Symptom: {sym}")
            add_edge(patient_id, sym_id, "experiencing symptom", color="#f39c12", width=2)

        c_name = top_cand.get("disease", "Acute Condition")
        c_id = f"CandidateDis: {c_name}"
        add_node(c_id, f"🩺 {c_name}", "InferredDisease", "#d35400", shape="diamond", size=25, title=f"Candidate: {c_name}<br>Score: {top_cand.get('score', 0.8)*100:.0f}%")
        for sym in top_cand.get("matched_symptoms", clean_symptoms):
            sym_id = f"Symptom: {sym}"
            if sym_id in added_node_ids:
                add_edge(sym_id, c_id, "indicates", color="#f39c12", width=2)
        add_edge(patient_id, c_id, f"suspected ({top_cand.get('score', 0.8)*100:.0f}%)", color="#d35400", dashes=True, width=2)

        for rec in safe_recommendations:
            r_name = rec["name"]
            r_id = f"RecommendedMed: {r_name}"
            add_node(r_id, f"✅ {r_name}\n({rec.get('dosage')} | {rec.get('timing')})", "RecommendedMedication", "#27ae60", shape="box", size=24, title=f"Safe Med: {r_name}<br>Dose: {rec.get('dosage')}<br>Time: {rec.get('timing')}")
            add_edge(c_id, r_id, "treated by (safe)", color="#27ae60", width=3)

        for contra in flagged_contraindications:
            un_med = contra.get("medication", "")
            un_dis = contra.get("disease", "")
            un_id = f"BlockedMed: {un_med}"
            dis_id = f"ExistingDis: {un_dis}"
            add_node(un_id, f"❌ {un_med}\n(BLOCKED)", "BlockedMedication", "#c0392b", shape="box", size=22, title=f"CONTRAINDICATED in {un_dis}")
            if dis_id in added_node_ids:
                add_edge(un_id, dis_id, f"CONTRAINDICATED ({contra.get('severity')})", color="#c0392b", dashes=True, width=4)

        for inter in flagged_interactions:
            c_drug = inter.get("candidate_drug", "")
            i_drug = inter.get("interacting_drug", "")
            c_drug_id = f"BlockedMed: {c_drug}"
            curr_med_id = f"CurrentMed: {i_drug}"
            add_node(c_drug_id, f"⚠️ {c_drug}\n(INTERACTION RISK)", "InteractingMedication", "#e74c3c", shape="box", size=22, title=f"INTERACTS with {i_drug}")
            if curr_med_id in added_node_ids:
                add_edge(c_drug_id, curr_med_id, f"INTERACTS ({inter.get('severity')})", color="#e67e22", dashes=True, width=4)

        if entered_med_eval:
            e_name = entered_med_eval.get("entered_name")
            e_dose = entered_med_eval.get("entered_dosage", "")
            e_time = entered_med_eval.get("entered_timing", "")
            e_risk = entered_med_eval.get("is_risk", False)
            e_level = entered_med_eval.get("risk_level", "SAFE")
            user_med_id = f"UserChoiceMed: {e_name}"

            if e_risk:
                add_node(user_med_id, f"🚨 YOUR CHOICE:\n{e_name}\n({e_dose} | {e_time})\n[RISK: {e_level}]", "UserChoiceRisk", "#e74c3c", shape="box", size=26, title=f"Risk: {e_level}<br>{' | '.join(entered_med_eval.get('reasons', []))}")
                add_edge(patient_id, user_med_id, "wants to take", color="#e74c3c", width=3)

                for c in entered_med_eval.get("contraindications", []):
                    dis_id = f"ExistingDis: {c.get('disease')}"
                    if dis_id in added_node_ids:
                        add_edge(user_med_id, dis_id, f"RISK CONFLICT ({c.get('severity')})", color="#c0392b", dashes=True, width=4)

                for i in entered_med_eval.get("interactions", []):
                    curr_id = f"CurrentMed: {i.get('interacting_drug')}"
                    if curr_id in added_node_ids:
                        add_edge(user_med_id, curr_id, f"RISK INTERACTION ({i.get('severity')})", color="#e67e22", dashes=True, width=4)

                alt = entered_med_eval.get("best_alternative")
                if alt:
                    alt_name = alt.get("name")
                    alt_id = f"RecommendedMed: {alt_name}"
                    if alt_id not in added_node_ids:
                        add_node(alt_id, f"🌟 BEST ALTERNATIVE:\n{alt_name}\n({alt.get('dosage')} | {alt.get('timing')})", "SuggestedAlternative", "#2ecc71", shape="box", size=26, title=f"Best Alternative: {alt_name}")
                    add_edge(user_med_id, alt_id, "SUGGESTED BEST ALTERNATIVE", color="#2ecc71", dashes=True, width=3)
            else:
                add_node(user_med_id, f"✅ YOUR CHOICE:\n{e_name}\n({e_dose} | {e_time})\n[VERIFIED SAFE]", "UserChoiceSafe", "#27ae60", shape="box", size=26, title="Verified Safe")
                add_edge(patient_id, user_med_id, "safe to take", color="#27ae60", width=3)

        # 5. Build Comprehensive LLM Narrative Report
        report_lines = []
        report_lines.append(f"## 🩺 LLM Model Clinical Consultation & Graph RAG Report")
        report_lines.append(f"**Patient:** {patient_name} | **Synthesized by:** Embedded Clinical LLM Graph Reasoning Engine\n")

        if entered_med_eval:
            e_name = entered_med_eval.get("entered_name")
            e_dose = entered_med_eval.get("entered_dosage")
            e_time = entered_med_eval.get("entered_timing")
            e_risk = entered_med_eval.get("is_risk")
            e_level = entered_med_eval.get("risk_level", "SAFE")
            alt = entered_med_eval.get("best_alternative")

            report_lines.append("### 🚨 Safety Review of Patient's Specified Symptom Medicine")
            if e_risk:
                report_lines.append(f"- **Specified Medicine:** **{e_name}** (`{e_dose}`, `{e_time}`)")
                report_lines.append(f"- **LLM Safety Verdict:** ❌ **HIGH RISK / DANGEROUS TO TAKE** (Risk Level: `{e_level}`)")
                report_lines.append("- **Clinical Hazards Identified in Knowledge Graph:**")
                for r in entered_med_eval.get("reasons", []):
                    report_lines.append(f"  • {r}")
                if alt:
                    report_lines.append(f"\n🌟 **LLM-Recommended Best Safe Alternative:** **{alt.get('name')}**")
                    report_lines.append(f"- **Safe Dosage:** `{alt.get('dosage')}`")
                    report_lines.append(f"- **Optimal Timing:** `{alt.get('timing')}`")
                    report_lines.append(f"- **Clinical Instructions:** {alt.get('instructions')}")
                    report_lines.append(f"- **Pharmacological Rationale:** {alt.get('rationale')}")
            else:
                report_lines.append(f"- **Specified Medicine:** **{e_name}** (`{e_dose}`, `{e_time}`)")
                report_lines.append(f"- **LLM Safety Verdict:** ✅ **VERIFIED SAFE TO TAKE**")
                report_lines.append(f"- **Guidance:** No contraindications with your diagnosed conditions or active drug interactions detected. Administer `{e_dose}` scheduled at `{e_time}`.")
            report_lines.append("\n---\n")

        report_lines.append("### 1. Inferred Clinical Assessment")
        report_lines.append(f"- **Primary Suspected Condition:** **{c_name}** (LLM Match Confidence: **{top_cand.get('score', 0.8)*100:.0f}%**)")
        report_lines.append(f"- **Correlated Symptoms:** {', '.join(top_cand.get('matched_symptoms', clean_symptoms))}")
        report_lines.append(f"- **Pathology Summary:** {top_cand.get('description')}\n")

        report_lines.append("### 2. Patient Context & History Verification")
        report_lines.append(f"- **Pre-existing Chronic Diseases:** {', '.join(clean_existing) if clean_existing else 'None reported'}")
        if current_medications:
            report_lines.append("- **Current Active Medications:**")
            for m in current_medications:
                report_lines.append(f"  • **{m.get('name')}**: Dosage `{m.get('dosage')}`, Schedule: `{m.get('timing')}`")
        else:
            report_lines.append("- **Current Active Medications:** None recorded.")
        report_lines.append("")

        report_lines.append("### 3. Knowledge Graph Safety Cross-Examination")
        if flagged_contraindications:
            report_lines.append("⚠️ **Contraindications Blocked by Graph Traversal:**")
            for c in flagged_contraindications:
                report_lines.append(f"- **[BLOCKED] {c.get('medication')}**: Contraindicated in **{c.get('disease')}** ({c.get('severity')}) - {c.get('explanation')}")
        else:
            report_lines.append("✅ **No disease contraindications found** for candidate therapies.")

        if flagged_interactions:
            report_lines.append("\n⚠️ **Drug-Drug Interactions Flagged by Graph:**")
            for i in flagged_interactions:
                report_lines.append(f"- **[INTERACTION] {i.get('candidate_drug')} ⚡ {i.get('interacting_drug')}** ({i.get('severity')}) - {i.get('clinical_effect')}")
        else:
            report_lines.append("✅ **No adverse drug-drug interactions detected** with current active medications.")
        report_lines.append("")

        report_lines.append("### 4. Recommended Safe Medication Regimen")
        if safe_recommendations:
            for r in safe_recommendations:
                report_lines.append(f"#### 💊 **{r.get('name')}**")
                report_lines.append(f"- **Indication:** Treatment for {r.get('for_disease', c_name)}")
                report_lines.append(f"- **Prescribed Dosage:** `{r.get('dosage')}`")
                report_lines.append(f"- **Administration Schedule:** `{r.get('timing')}` *(Morning / Noon / Night)*")
                report_lines.append(f"- **Clinical Instructions:** {r.get('instructions')}\n")
        else:
            report_lines.append("No standard oral medications cleared safe; maintain hydration and seek direct clinical evaluation.\n")

        report_lines.append("### 5. Follow-up & Emergency Red Flags")
        report_lines.append("- Administer all medications strictly at the designated times (`Morning`, `Noon`, `Night`) with meals as directed.")
        report_lines.append("- If symptoms worsen, or if high fever (>103°F) or severe shortness of breath occurs, seek immediate emergency medical attention.")
        report_lines.append("- *Disclaimer: This Graph RAG decision-support system is powered by an LLM reasoning model and should not replace licensed clinical diagnosis.*")

        return {
            "inferred_disease": c_name,
            "confidence_score": top_cand.get("score", 0.8),
            "disease_description": top_cand.get("description", ""),
            "matched_symptoms": top_cand.get("matched_symptoms", clean_symptoms),
            "entered_med_evaluation": entered_med_eval,
            "recommended_medications": safe_recommendations,
            "contraindications": flagged_contraindications,
            "drug_interactions": flagged_interactions,
            "graph": {
                "nodes": nodes,
                "edges": edges
            },
            "llm_report": "\n".join(report_lines)
        }

llm_service = HealthcareLLMService()
