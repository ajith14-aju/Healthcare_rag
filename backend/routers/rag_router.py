import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import List, Dict, Any, Optional
from backend.database.session import get_db
from backend.database.models import User, ConsultationHistory
from backend.routers.auth_router import get_current_user
from backend.rag.graph_rag_engine import graph_rag_engine
from backend.graph.knowledge_graph import knowledge_graph
from backend.graph.neo4j_client import neo4j_client

router = APIRouter(prefix="/rag", tags=["Graph RAG Engine"])

class MedicationItem(BaseModel):
    name: str
    dosage: str  # e.g., "500 mg"
    timing: str  # e.g., "Morning", "Noon", "Night", "Morning, Night"

class PatientConsultationRequest(BaseModel):
    user_id: Optional[int] = None
    patient_name: str
    existing_diseases: List[str] = [] # list of already associated diseases (or empty/['None'])
    current_medications: List[MedicationItem] = [] # medications patient is already taking
    new_symptoms: List[str] = [] # newly developed symptoms
    user_query: Optional[str] = None
    entered_symptom_medication: Optional[MedicationItem] = None # medicine patient is taking/planning to take for new symptom
    custom_api_key: Optional[str] = None # optional OpenAI / Gemini API key
    llm_provider: Optional[str] = "auto" # "auto", "openai", "gemini", or "local"

@router.post("/analyze")
def analyze_patient_case(
    req: PatientConsultationRequest,
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    target_user_id = current_user.id if current_user else req.user_id
    patient_display_name = current_user.full_name if current_user else req.patient_name

    meds_dict_list = [
        {"name": m.name, "dosage": m.dosage, "timing": m.timing}
        for m in req.current_medications
    ]

    entered_med_dict = None
    if req.entered_symptom_medication and req.entered_symptom_medication.name:
        entered_med_dict = {
            "name": req.entered_symptom_medication.name,
            "dosage": req.entered_symptom_medication.dosage,
            "timing": req.entered_symptom_medication.timing
        }

    # Execute LLM-driven Graph RAG reasoning pipeline
    result = graph_rag_engine.analyze_patient_case(
        patient_name=patient_display_name,
        existing_diseases=req.existing_diseases,
        current_medications=meds_dict_list,
        new_symptoms=req.new_symptoms,
        user_query=req.user_query,
        entered_symptom_medication=entered_med_dict,
        custom_api_key=req.custom_api_key,
        llm_provider=req.llm_provider or "auto"
    )

    # Persist consultation if user_id is provided
    if target_user_id:
        try:
            inferred_str = ", ".join([str(c.get("disease", c.get("name", "Condition"))) for c in result.get("candidate_diseases", [])])
            rec_meds_str = ", ".join([f"{m.get('name', 'Medication')} ({m.get('dosage', 'Standard dose')}, {m.get('timing', 'As directed')})" for m in result.get("recommended_medications", [])])
            contra_str = "; ".join([f"{c.get('medication', 'Med')} x {c.get('disease', 'Condition')}" for c in result.get("contraindications", [])])
            inter_str = "; ".join([f"{i.get('candidate_drug', 'Drug1')} x {i.get('interacting_drug', 'Drug2')}" for i in result.get("drug_interactions", [])])
            all_warnings = f"Contraindications: {contra_str} | Interactions: {inter_str}"

            consult = ConsultationHistory(
                user_id=target_user_id,
                symptoms_reported=", ".join(req.new_symptoms),
                query_text=req.user_query or "Symptom and medication analysis",
                inferred_conditions=inferred_str,
                recommended_medications=rec_meds_str,
                contraindications_detected=all_warnings,
                graph_json=json.dumps(result.get("graph_data", {})),
                ai_report=result.get("ai_report", "")
            )
            db.add(consult)
            db.commit()
        except Exception as e:
            db.rollback()

    return result

@router.get("/ontology")
def get_medical_ontology():
    """Returns lists of diseases, symptoms, medications, and timing options for UI selection."""
    return {
        "diseases": knowledge_graph.get_all_diseases(),
        "symptoms": knowledge_graph.get_all_symptoms(),
        "medications": knowledge_graph.get_all_medications(),
        "timing_options": [
            "Morning",
            "Noon",
            "Night",
            "Morning, Night",
            "Morning, Noon, Night",
            "As needed (SOS)"
        ]
    }

@router.get("/status")
def get_graph_status():
    """Returns status of Graph DB and Knowledge Graph."""
    return {
        "neo4j_connected": neo4j_client.is_connected,
        "neo4j_uri": neo4j_client._driver.address if (neo4j_client.is_connected and neo4j_client._driver) else "Local Embedded Graph",
        "total_nodes": knowledge_graph.graph.number_of_nodes(),
        "total_edges": knowledge_graph.graph.number_of_edges(),
        "diseases_count": len(knowledge_graph.raw_data.get("diseases", [])),
        "contraindications_count": len(knowledge_graph.raw_data.get("contraindications", [])),
        "drug_interactions_count": len(knowledge_graph.raw_data.get("drug_interactions", []))
    }

class TextExtractionRequest(BaseModel):
    clinical_text: str

@router.post("/extract")
def extract_entities_from_records(req: TextExtractionRequest):
    """
    Objective 3: Automatically extracts symptoms, diseases, medications (dosage & timing),
    and relationships from unstructured patient records and clinical reference documents.
    """
    from backend.graph.entity_extractor import clinical_entity_extractor
    return clinical_entity_extractor.extract_from_clinical_text(req.clinical_text)
