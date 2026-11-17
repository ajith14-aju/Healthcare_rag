import json
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(150), nullable=False)
    age = Column(Integer, nullable=True)
    gender = Column(String(20), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    conditions = relationship("PatientCondition", back_populates="user", cascade="all, delete-orphan")
    medications = relationship("PatientMedication", back_populates="user", cascade="all, delete-orphan")
    consultations = relationship("ConsultationHistory", back_populates="user", cascade="all, delete-orphan")


class PatientCondition(Base):
    __tablename__ = "patient_conditions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    disease_name = Column(String(150), nullable=False)
    status = Column(String(50), default="active")  # active, managed, none
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="conditions")


class PatientMedication(Base):
    __tablename__ = "patient_medications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    associated_disease = Column(String(150), nullable=True)
    medication_name = Column(String(150), nullable=False)
    dosage = Column(String(100), nullable=False)  # e.g., "500 mg", "10 mg"
    timing = Column(String(100), nullable=False)  # Morning, Noon, Night, or combination
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="medications")


class ConsultationHistory(Base):
    __tablename__ = "consultation_history"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    symptoms_reported = Column(Text, nullable=False)
    query_text = Column(Text, nullable=True)
    inferred_conditions = Column(Text, nullable=True)
    recommended_medications = Column(Text, nullable=True)
    contraindications_detected = Column(Text, nullable=True)
    graph_json = Column(Text, nullable=True)
    ai_report = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="consultations")
