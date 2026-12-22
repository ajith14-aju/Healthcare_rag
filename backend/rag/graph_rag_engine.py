import logging
from typing import List, Dict, Any, Optional
from backend.graph.knowledge_graph import knowledge_graph
from backend.graph.visualizer import generate_interactive_graph_html
from backend.vector.vector_store import vector_store
from backend.rag.llm_service import llm_service

logger = logging.getLogger(__name__)

class HealthcareGraphRAGEngine:
    """
    LLM-Powered Graph RAG Reasoning Orchestrator.
    Combines:
    1. Vector Retrieval: Semantic chunk search from clinical monographs
    2. LLM Model Graph Generation: Dynamically synthesizes the complete patient knowledge graph (nodes, edges, risk links)
    3. LLM Clinical Judgment: Synthesizes safe prescription regimens with dosage & timings (Morning, Noon, Night)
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
        entered_symptom_medication: Optional[Dict[str, str]] = None, # {"name", "dosage", "timing"}
        custom_api_key: Optional[str] = None,
        llm_provider: str = "ollama"
    ) -> Dict[str, Any]:
        """
        Executes complete LLM-driven Graph RAG pipeline:
        - Retrieves relevant clinical monograph evidence via vector similarity
        - Calls the LLM Model to dynamically generate the Patient RAG Knowledge Graph
        - Evaluates user-entered symptom medication (Risk vs Safe & Best Alternative)
        - Computes safe medications with dosage and timing (Morning/Noon/Night)
        - Renders interactive Vis.js graph visualizer and structured clinical cards
        """
        clean_existing_diseases = [d.strip() for d in existing_diseases if d and d.strip().lower() != "none"]
        clean_symptoms = [s.strip() for s in new_symptoms if s and s.strip()]

        # 1. Vector DB: Retrieve semantic context chunks from medical monographs
        query_context = f"{' '.join(clean_symptoms)} {' '.join(clean_existing_diseases)} {user_query or ''}"
        vector_chunks = self.vector_db.search(query_context, top_k=3)

        # 2. LLM Model: Dynamically synthesize the RAG Knowledge Graph & Consultation Report
        llm_output = self.llm.generate_rag_graph_and_report(
            patient_name=patient_name,
            existing_diseases=clean_existing_diseases,
            current_medications=current_medications,
            new_symptoms=clean_symptoms,
            user_query=user_query,
            entered_symptom_medication=entered_symptom_medication,
            vector_context=vector_chunks,
            ontology_context=self.kg.raw_data,
            custom_api_key=custom_api_key,
            provider=llm_provider
        )

        patient_graph_data = llm_output.get("graph", {"nodes": [], "edges": []})
        patient_graph_data["summary"] = {
            "patient": patient_name,
            "existing_diseases": clean_existing_diseases,
            "current_medications": current_medications,
            "symptoms": clean_symptoms,
            "safe_medications_count": len(llm_output.get("recommended_medications", [])),
            "contraindications_count": len(llm_output.get("contraindications", [])),
            "drug_interactions_count": len(llm_output.get("drug_interactions", [])),
            "llm_provider": llm_output.get("llm_provider")
        }

        # 3. Generate interactive HTML graph visualization from LLM-generated graph
        graph_html = generate_interactive_graph_html(
            graph_data=patient_graph_data,
            height="580px",
            title=f"LLM-Generated RAG Knowledge Graph for {patient_name}"
        )

        inferred_cand = [{
            "disease": llm_output.get("inferred_disease", "Acute Condition"),
            "score": llm_output.get("confidence_score", 0.8),
            "description": llm_output.get("disease_description", ""),
            "matched_symptoms": llm_output.get("matched_symptoms", clean_symptoms)
        }]

        return {
            "patient_name": patient_name,
            "existing_diseases": clean_existing_diseases,
            "current_medications": current_medications,
            "symptoms_reported": clean_symptoms,
            "entered_med_evaluation": llm_output.get("entered_med_evaluation"),
            "candidate_diseases": inferred_cand,
            "recommended_medications": llm_output.get("recommended_medications", []),
            "contraindications": llm_output.get("contraindications", []),
            "drug_interactions": llm_output.get("drug_interactions", []),
            "lifestyle_guidance": llm_output.get("lifestyle_guidance", {}),
            "vector_context": vector_chunks,
            "ai_report": llm_output.get("llm_report", ""),
            "llm_report": llm_output.get("llm_report", ""),
            "llm_provider": llm_output.get("llm_provider"),
            "model_metadata": llm_output.get("model_metadata", {}),
            "graph_data": patient_graph_data,
            "graph_html": graph_html
        }

graph_rag_engine = HealthcareGraphRAGEngine()
