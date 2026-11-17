from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session
from typing import List, Optional
from backend.database.session import get_db
from backend.database.models import User, PatientCondition, PatientMedication, ConsultationHistory
from backend.routers.auth_router import get_current_user

router = APIRouter(prefix="/patient", tags=["Patient Profile"])

class ConditionCreate(BaseModel):
    disease_name: str
    status: str = "active"

class MedicationCreate(BaseModel):
    associated_disease: Optional[str] = None
    medication_name: str
    dosage: str  # e.g., "500 mg"
    timing: str  # e.g., "Morning, Night"
    notes: Optional[str] = None

@router.get("/profile")
def get_patient_profile(
    user_id: Optional[int] = None,
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    target_user_id = current_user.id if current_user else user_id
    if not target_user_id:
        raise HTTPException(status_code=400, detail="User identification required")

    user = db.query(User).filter(User.id == target_user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    conditions = db.query(PatientCondition).filter(PatientCondition.user_id == target_user_id).all()
    medications = db.query(PatientMedication).filter(PatientMedication.user_id == target_user_id).all()

    return {
        "user_id": user.id,
        "full_name": user.full_name,
        "age": user.age,
        "gender": user.gender,
        "conditions": [{"id": c.id, "disease_name": c.disease_name, "status": c.status} for c in conditions],
        "medications": [
            {
                "id": m.id,
                "name": m.medication_name,
                "dosage": m.dosage,
                "timing": m.timing,
                "associated_disease": m.associated_disease,
                "notes": m.notes
            }
            for m in medications
        ]
    }

@router.post("/conditions")
def set_patient_conditions(
    conditions: List[ConditionCreate],
    user_id: Optional[int] = None,
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    target_user_id = current_user.id if current_user else user_id
    if not target_user_id:
        raise HTTPException(status_code=400, detail="User identification required")

    # Clear prior active conditions and insert new
    db.query(PatientCondition).filter(PatientCondition.user_id == target_user_id).delete()
    for c in conditions:
        cond_obj = PatientCondition(
            user_id=target_user_id,
            disease_name=c.disease_name.strip(),
            status=c.status
        )
        db.add(cond_obj)
    db.commit()
    return {"message": "Patient conditions updated successfully"}

@router.post("/medications")
def set_patient_medications(
    medications: List[MedicationCreate],
    user_id: Optional[int] = None,
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    target_user_id = current_user.id if current_user else user_id
    if not target_user_id:
        raise HTTPException(status_code=400, detail="User identification required")

    # Replace medications
    db.query(PatientMedication).filter(PatientMedication.user_id == target_user_id).delete()
    for m in medications:
        med_obj = PatientMedication(
            user_id=target_user_id,
            associated_disease=m.associated_disease,
            medication_name=m.medication_name.strip(),
            dosage=m.dosage.strip(),
            timing=m.timing.strip(),
            notes=m.notes
        )
        db.add(med_obj)
    db.commit()
    return {"message": "Patient medications updated successfully"}

@router.get("/consultations")
def get_consultations(
    user_id: Optional[int] = None,
    current_user: Optional[User] = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    target_user_id = current_user.id if current_user else user_id
    if not target_user_id:
        raise HTTPException(status_code=400, detail="User identification required")

    records = db.query(ConsultationHistory).filter(
        ConsultationHistory.user_id == target_user_id
    ).order_by(ConsultationHistory.created_at.desc()).all()

    return [
        {
            "id": r.id,
            "created_at": r.created_at.isoformat(),
            "symptoms_reported": r.symptoms_reported,
            "inferred_conditions": r.inferred_conditions,
            "recommended_medications": r.recommended_medications,
            "contraindications": r.contraindications_detected,
            "ai_report": r.ai_report
        }
        for r in records
    ]
