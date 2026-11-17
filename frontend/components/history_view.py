import streamlit as st
import json
from backend.database.session import SessionLocal
from backend.database.models import ConsultationHistory

def render_history_view(user_id: int):
    st.markdown("### 🕒 Patient Consultation History")
    db = SessionLocal()
    try:
        records = db.query(ConsultationHistory).filter(
            ConsultationHistory.user_id == user_id
        ).order_by(ConsultationHistory.created_at.desc()).all()

        if not records:
            st.info("No prior consultations recorded for this account. Run an analysis from the 'New Consultation' tab.")
            return

        st.write(f"Found **{len(records)}** past clinical evaluations:")

        for r in records:
            date_str = r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "N/A"
            with st.expander(f"📅 Consultation on {date_str} — Symptoms: {r.symptoms_reported[:40]}..."):
                st.markdown(f"**Symptoms Reported:** `{r.symptoms_reported}`")
                st.markdown(f"**Inferred Condition(s):** `{r.inferred_conditions}`")
                st.markdown(f"**Recommended Safe Medication(s):** `{r.recommended_medications}`")
                if r.contraindications_detected:
                    st.markdown(f"**Safety Flags:** `{r.contraindications_detected}`")
                st.markdown("---")
                st.markdown("**AI Report Summary:**")
                st.markdown(r.ai_report)
    finally:
        db.close()
