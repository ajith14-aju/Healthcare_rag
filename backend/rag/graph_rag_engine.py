import logging
from typing import List, Dict, Any, Optional
from backend.graph.knowledge_graph import knowledge_graph
from backend.graph.visualizer import generate_interactive_graph_html
from backend.vector.vector_store import vector_store
from backend.rag.llm_service import llm_service

logger = logging.getLogger(__name__)

class HealthcareGraphRAGEngine:
    """
    Main Graph RAG Reasoning Orchestrator.
    Combines:
    1. Graph Traversal: Symptom -> Disease -> Medication -> Contraindication/Interaction Checks
    2. Vector Retrieval: Semantic chunk search from clinical monographs
    3. AI Judgment: Clinical LLM synthesis + Visual Graph generation
    """

    def __init__(self):
        self.kg = knowledge_graph
        self.vector_db = vector_store
        self.llm = llm_service

    def analyze_patient_case(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]], # [{name, dosage, timing}]
        new_symptoms: List[str],
        user_query: Optional[str] = None,
        entered_symptom_medication: Optional[Dict[str, str]] = None # {"name", "dosage", "timing"}
    ) -> Dict[str, Any]:
        """
        Executes complete Graph RAG pipeline:
        - Match symptoms to candidate diseases
        - Fetch candidate treatments from Knowledge Graph
        - Check contraindications against existing diseases
        - Check drug interactions against current medications
        - Filter safe medications with dosage and timing (Morning/Noon/Night)
        - Evaluate user-entered symptom medication: determine if risk or safe; if risk, suggest best alternative
        - Retrieve vector monograph passages
        - Synthesize AI clinical report
        - Generate interactive graph data and HTML visualizer
        """
        # Clean inputs
        clean_existing_diseases = [d.strip() for d in existing_diseases if d and d.strip().lower() != "none"]
        curr_med_names = [m.get("name", "").strip() for m in current_medications if m.get("name")]
        clean_symptoms = [s.strip() for s in new_symptoms if s and s.strip()]

        # 1. Graph: Match candidate diseases by reported symptoms
        candidate_diseases = self.kg.match_diseases_by_symptoms(clean_symptoms)

        # 2. Graph: Analyze candidate medications, contraindications, and drug interactions
        safe_recommendations = []
        flagged_contraindications = []
        flagged_interactions = []
        evaluated_meds = set()

        for cand in candidate_diseases:
            d_name = cand["disease"]
            for med in cand.get("standard_medications", []):
                m_name = med["name"]
                if m_name in evaluated_meds:
                    continue
                evaluated_meds.add(m_name)

                # Check contraindications against patient's existing diseases
                c_flags = self.kg.check_contraindications(m_name, clean_existing_diseases)
                # Check drug-drug interactions against patient's current medications
                i_flags = self.kg.check_drug_interactions(m_name, curr_med_names)

                if c_flags:
                    flagged_contraindications.extend(c_flags)
                if i_flags:
                    flagged_interactions.extend(i_flags)

                # If no critical contraindication or dangerous interaction, mark as safe recommendation
                is_blocked = False
                for c in c_flags:
                    if c.get("severity") in ("CRITICAL", "HIGH"):
                        is_blocked = True
                        break
                for i in i_flags:
                    if i.get("severity") in ("CRITICAL", "DANGEROUS", "HIGH"):
                        is_blocked = True
                        break

                if not is_blocked:
                    safe_recommendations.append({
                        "name": m_name,
                        "for_disease": d_name,
                        "dosage": med.get("default_dosage", "As prescribed"),
                        "timing": med.get("default_time", "Morning, Night"),
                        "instructions": med.get("instructions", "Follow physician guidance")
                    })

        # 3. Evaluate User-Entered Symptom Medication (Check Risk & Find Best Alternative)
        entered_med_eval = None
        if entered_symptom_medication and entered_symptom_medication.get("name"):
            entered_med_eval = self.kg.evaluate_entered_symptom_medication(
                entered_med=entered_symptom_medication,
                existing_diseases=clean_existing_diseases,
                current_medications=curr_med_names,
                candidate_diseases=candidate_diseases,
                safe_recommendations=safe_recommendations
            )

        # 4. Vector DB: Retrieve semantic context chunks
        query_context = f"{' '.join(clean_symptoms)} {' '.join(clean_existing_diseases)} {user_query or ''}"
        vector_chunks = self.vector_db.search(query_context, top_k=3)

        # 5. Construct Patient-Specific Knowledge Graph
        patient_graph_data = self.kg.build_patient_graph(
            patient_name=patient_name,
            existing_diseases=clean_existing_diseases,
            current_medications=current_medications,
            new_symptoms=clean_symptoms,
            candidate_diseases=candidate_diseases,
            recommended_medications=safe_recommendations,
            flagged_contraindications=flagged_contraindications,
            flagged_interactions=flagged_interactions,
            entered_med_eval=entered_med_eval
        )

        # 6. Generate interactive HTML graph visualization
        graph_html = generate_interactive_graph_html(
            graph_data=patient_graph_data,
            height="580px",
            title=f"Graph RAG Clinical Reasoning for {patient_name}"
        )

        # 7. LLM Clinical Judgment
        ai_report = self.llm.generate_clinical_judgment(
            patient_name=patient_name,
            existing_diseases=clean_existing_diseases,
            current_medications=current_medications,
            new_symptoms=clean_symptoms,
            candidate_diseases=candidate_diseases,
            recommended_medications=safe_recommendations,
            contraindications=flagged_contraindications,
            drug_interactions=flagged_interactions,
            vector_context=vector_chunks,
            entered_med_evaluation=entered_med_eval
        )

        return {
            "patient_name": patient_name,
            "existing_diseases": clean_existing_diseases,
            "current_medications": current_medications,
            "symptoms_reported": clean_symptoms,
            "entered_med_evaluation": entered_med_eval,
            "candidate_diseases": candidate_diseases,
            "recommended_medications": safe_recommendations,
            "contraindications": flagged_contraindications,
            "drug_interactions": flagged_interactions,
            "vector_context": vector_chunks,
            "ai_report": ai_report,
            "graph_data": patient_graph_data,
            "graph_html": graph_html
        }

graph_rag_engine = HealthcareGraphRAGEngine()
