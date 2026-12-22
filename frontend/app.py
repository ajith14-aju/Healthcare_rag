import sys
from pathlib import Path

# Ensure project root is in sys.path so imports resolve regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time
import streamlit as st

# Streamlit Page Setup - MUST BE THE FIRST STREAMLIT INVOCATION
st.set_page_config(
    page_title="Healthcare Graph RAG | Knowledge Graph Retrieval",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

from frontend.styles import get_custom_css
from frontend.components.auth_view import render_auth_view
from frontend.components.intake_form import render_patient_intake_form
from frontend.components.graph_viewer import render_graph_view
from frontend.components.clinical_report import render_clinical_report_view
from frontend.components.history_view import render_history_view
from frontend.components.evaluation_view import render_evaluation_view
from backend.rag.graph_rag_engine import graph_rag_engine
from backend.graph.knowledge_graph import knowledge_graph
from backend.graph.visualizer import generate_interactive_graph_html
from backend.database.session import init_db

# Initialize database
init_db()

# Apply Light Clinical Healthcare styling
st.markdown(get_custom_css(), unsafe_allow_html=True)

@st.dialog("👤 Patient Profile & Medical Details")
def show_user_profile_dialog(user_dict: dict):
    """Displays full patient profile, medical history, active meds, and allows editing demographics."""
    from backend.database.session import SessionLocal
    from backend.database.models import User, PatientCondition, PatientMedication, ConsultationHistory

    db = SessionLocal()
    try:
        db_user = db.query(User).filter(User.id == user_dict.get("id")).first()
        db_conditions = db.query(PatientCondition).filter(PatientCondition.user_id == user_dict.get("id")).all()
        db_meds = db.query(PatientMedication).filter(PatientMedication.user_id == user_dict.get("id")).all()
        consult_count = db.query(ConsultationHistory).filter(ConsultationHistory.user_id == user_dict.get("id")).count()

        created_str = db_user.created_at.strftime("%Y-%m-%d") if (db_user and db_user.created_at) else "N/A"
        st.markdown(
            f"""
            <div style="background:#1e293b; padding:16px 20px; border-radius:12px; border:1px solid #334155; margin-bottom:14px;">
              <div style="font-size:12px; color:#94a3b8; text-transform:uppercase; font-weight:700;">Patient Account</div>
              <div style="font-size:22px; font-weight:700; color:#38bdf8; margin-top:4px;">👤 {db_user.full_name if db_user else user_dict.get('full_name')}</div>
              <div style="font-size:13px; color:#cbd5e1; margin-top:4px;">
                <strong>Patient ID:</strong> <code>{user_dict.get('username', 'N/A')}</code> &nbsp;|&nbsp;
                <strong>Member Since:</strong> {created_str} &nbsp;|&nbsp;
                <strong>Consultations:</strong> {consult_count}
              </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Medical History Summary
        col_c, col_m = st.columns(2)
        with col_c:
            st.markdown("#### 🏥 Pre-Existing Conditions")
            session_diseases = st.session_state.get("selected_diseases", [])
            all_diseases = list(dict.fromkeys([c.disease_name for c in db_conditions] + session_diseases))
            if all_diseases:
                for d in all_diseases:
                    st.markdown(f"- **{d}**")
            else:
                st.caption("No pre-existing conditions recorded.")

        with col_m:
            st.markdown("#### 💊 Active Medications")
            session_meds = st.session_state.get("current_meds_list", [])
            displayed = set()
            if db_meds or session_meds:
                for m in db_meds:
                    key = m.medication_name.lower()
                    if key not in displayed:
                        displayed.add(key)
                        st.markdown(f"- **{m.medication_name}** (`{m.dosage}` | `{m.timing}`)")
                for m in session_meds:
                    name = m.get("name", "")
                    if name and name.lower() not in displayed:
                        displayed.add(name.lower())
                        st.markdown(f"- **{name}** (`{m.get('dosage', 'N/A')}` | `{m.get('timing', 'N/A')}`)")
            else:
                st.caption("No active medications recorded.")

        st.markdown("---")
        st.markdown("#### ✏️ Update Patient Details")
        with st.form("edit_profile_form"):
            new_name = st.text_input("Full Name", value=db_user.full_name if db_user else user_dict.get("full_name", ""))
            c1, c2 = st.columns(2)
            with c1:
                curr_age = db_user.age if (db_user and db_user.age is not None) else (user_dict.get("age") or 30)
                new_age = st.number_input("Age", min_value=1, max_value=120, value=int(curr_age))
            with c2:
                gender_opts = ["Male", "Female", "Other", "Prefer not to say"]
                curr_gender = db_user.gender if (db_user and db_user.gender in gender_opts) else "Male"
                new_gender = st.selectbox("Gender", options=gender_opts, index=gender_opts.index(curr_gender))

            if st.form_submit_button("💾 Save Profile Changes", use_container_width=True):
                if db_user and new_name.strip():
                    db_user.full_name = new_name.strip()
                    db_user.age = int(new_age)
                    db_user.gender = new_gender
                    db.commit()
                    st.session_state["user"]["full_name"] = db_user.full_name
                    st.session_state["user"]["age"] = db_user.age
                    st.session_state["user"]["gender"] = db_user.gender
                    st.success("Profile updated successfully!")
                    st.rerun()
    finally:
        db.close()


@st.dialog("📖 How Healthcare Graph RAG Works & User Guide", width="large")
def show_instructions_dialog():
    """Displays system architecture explanation and end-user instructions."""
    st.markdown(
        "**Healthcare Graph RAG** is an AI-powered clinical decision-support system that connects "
        "patient medical history, clinical pharmacology monographs, and Knowledge Graph reasoning "
        "to evaluate medication safety and generate interactive clinical reports."
    )

    st.markdown("---")
    st.markdown("#### ⚙️ How Our System Works")
    st.markdown(
        """
        1. **Patient Intake:** Collects your pre-existing conditions, active medications (with dosages & `Morning` / `Noon` / `Night` schedules), newly reported symptoms, and any planned medication.
        2. **Hybrid Retrieval (Vector + Knowledge Graph):** Searches clinical pharmacology monographs using TF-IDF cosine similarity while loading structured disease, symptom, and drug relationships from the medical ontology.
        3. **LLM Clinical Safety Cross-Check:** Evaluates candidate drugs against your pre-existing conditions and active medications to detect contraindications and drug–drug interactions.
        4. **Interactive Knowledge Graph & Report:** Renders a color-coded `Vis.js` Knowledge Graph (red dashed edges for risks/conflicts, green edges for safe alternatives) alongside a structured prescription and lifestyle report.
        """
    )

    st.markdown("#### 🌟 How It Helps End Users")
    st.markdown(
        """
        - **Prevents Harmful Medication Conflicts:** Flags if a planned drug conflicts with an existing condition (e.g., NSAIDs with Hypertension or Peptic Ulcers) or an active medication.
        - **Suggests Safer Alternatives:** Recommends safer replacement therapies with structured `Morning`, `Noon`, and `Night` dosage schedules.
        - **Visual Explainability:** Lets patients and clinicians visually trace *why* a medication is flagged or approved instead of relying on black-box text.
        - **Auto-Extract from Clinical Documents:** Converts uploaded PDFs, JPEGs, or raw doctor notes into structured entities and an interactive Knowledge Graph.
        - **Saved Consultation History:** Stores past assessments and reports under your profile for easy follow-up.
        """
    )

    st.markdown("#### 🧭 How to Get Started")
    st.markdown(
        """
        1. **Sign In or Register** using the form on this page.
        2. Open **🩺 New Clinical Consultation** to enter your medical history, symptoms, and planned medication, or use **📄 Auto-Extract from Clinical Documents** to analyze a medical report.
        3. Review the **🕸️ Knowledge Graph Judgment** and **📋 Clinical Prescriptions & Report** tabs, and revisit past checks anytime in **🕒 Consultation History**.
        """
    )


# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏥 Healthcare Graph RAG")
    st.caption("Relational & Connected Medical Decision Support")

    # Default LLM provider
    selected_provider = "ollama"
    custom_key = ""

    # User Profile card if logged in (clickable to open full user details)
    user = st.session_state.get("user")
    if user:
        st.markdown(
            f"""
            <div style="background:#1e293b; padding:12px 16px; border-radius:10px; border:1px solid #334155; margin-bottom:8px;">
              <div style="font-size:12px; color:#94a3b8; text-transform:uppercase; font-weight:700;">Active Patient Profile</div>
              <div style="font-size:16px; font-weight:700; color:#38bdf8;">👤 {user.get('full_name')}</div>
              <div style="font-size:12px; color:#cbd5e1;">Age: {user.get('age', 'N/A')} | Gender: {user.get('gender', 'N/A')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        col_prof, col_out = st.columns(2)
        with col_prof:
            if st.button("👤 Profile Details", use_container_width=True, key="open_profile_btn"):
                show_user_profile_dialog(user)
        with col_out:
            if st.button("🚪 Sign Out", use_container_width=True):
                st.session_state.clear()
                st.rerun()
    else:
        st.info("👋 Please Sign In or Register to access personalized consultations and medical graph history.")
        if st.button("📖 Instructions & How It Works", use_container_width=True, key="open_instructions_btn"):
            show_instructions_dialog()

    st.markdown("---")


# -------------------------------------------------------------
# MAIN APP BODY
# -------------------------------------------------------------
if not st.session_state.get("user"):
    render_auth_view()
else:
    st.markdown(
        """
        <div class="healthcare-banner">
          <div>
            <div class="healthcare-banner-title">🏥 Healthcare Graph RAG — Clinical Decision Support</div>
            <div class="healthcare-banner-sub">Connected Patient History, Contraindication Screening &amp; Medication Safety Network</div>
          </div>
          <div class="healthcare-status-pill">⚕️ Clinical Safety Active</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    user = st.session_state["user"]
    if st.session_state.pop("just_signed_in", False):
        st.session_state["consultation_view"] = "intake"
        st.session_state["intake_step"] = "pre_existing"
        import streamlit.components.v1 as components
        components.html(
            "<script>window.parent.document.querySelector('section.main')?.scrollTo({top: 0, behavior: 'instant'});</script>",
            height=0
        )

    app_tab1, app_tab_extract, app_tab_eval, app_tab3 = st.tabs([
        "🩺 New Clinical Consultation",
        "📄 Upload Document/Clinical Related Text",
        "📈 Performance & Accuracy Evaluation",
        "🕒 Consultation History"
    ])

    # ---------------------------------------------------------
    # TAB 1: NEW CONSULTATION & GRAPH RAG
    # ---------------------------------------------------------
    with app_tab1:
        if "consultation_view" not in st.session_state:
            st.session_state["consultation_view"] = "intake"

        if st.session_state["consultation_view"] == "results" and "last_analysis_result" in st.session_state:
            import streamlit.components.v1 as components
            components.html(
                "<script>window.parent.document.querySelector('section.main')?.scrollTo({top: 0, behavior: 'instant'});</script>",
                height=0
            )

            col_back, col_title = st.columns([0.6, 11.4])
            with col_back:
                if st.button("⬅️", key="back_to_intake_btn", help="Back to Intake"):
                    st.session_state["consultation_view"] = "intake"
                    st.rerun()
            with col_title:
                st.markdown("## 📊 Clinical Judgment & Knowledge Graph Analysis")

            res = st.session_state["last_analysis_result"]
            view_tab_graph, view_tab_report = st.tabs(["🕸️ Knowledge Graph Judgment", "📋 Clinical Prescriptions & Report"])

            with view_tab_graph:
                render_graph_view(res["graph_html"], res["graph_data"])

            with view_tab_report:
                render_clinical_report_view(res)

        else:
            st.session_state["consultation_view"] = "intake"
            head_left, head_right = st.columns([4, 1.5])
            with head_left:
                st.subheader(f"🩺 Patient Consultation: {user.get('full_name')}")
            with head_right:
                if st.button("👤 View My Profile", use_container_width=True, key="header_profile_btn"):
                    show_user_profile_dialog(user)

            form_data = render_patient_intake_form()

            if form_data["analyze_clicked"]:
                if not form_data["new_symptoms"] and not form_data.get("uploaded_pdf_text"):
                    st.warning("⚠️ Please select or type at least one new symptom (or upload a clinical PDF document) to analyze.")
                else:
                    effective_symptoms = form_data["new_symptoms"] or ["General Clinical Review"]
                    with st.spinner("Constructing RAG Knowledge Graph and cross-examining contraindications..."):
                        t0 = time.perf_counter()
                        result = graph_rag_engine.analyze_patient_case(
                            patient_name=user.get("full_name"),
                            existing_diseases=form_data["existing_diseases"],
                            current_medications=form_data["current_medications"],
                            new_symptoms=effective_symptoms,
                            user_query=form_data["user_query"],
                            entered_symptom_medication=form_data.get("entered_symptom_medication"),
                            custom_api_key=custom_key.strip() if custom_key else None,
                            llm_provider=selected_provider
                        )
                        st.session_state["last_analysis_latency_ms"] = (time.perf_counter() - t0) * 1000.0
                        st.session_state["last_analysis_result"] = result

                        # Save to DB history
                        from backend.database.session import SessionLocal
                        from backend.database.models import ConsultationHistory
                        db = SessionLocal()
                        try:
                            inferred_str = ", ".join([str(c.get("disease", c.get("name", "Condition"))) for c in result.get("candidate_diseases", [])])
                            rec_meds_str = ", ".join([f"{m.get('name', 'Medication')} ({m.get('dosage', 'Standard dose')}, {m.get('timing', 'As directed')})" for m in result.get("recommended_medications", [])])
                            contra_str = "; ".join([f"{c.get('medication', 'Med')} x {c.get('disease', 'Condition')}" for c in result.get("contraindications", [])])
                            inter_str = "; ".join([f"{i.get('candidate_drug', 'Drug1')} x {i.get('interacting_drug', 'Drug2')}" for i in result.get("drug_interactions", [])])
                            all_warnings = f"Contraindications: {contra_str} | Interactions: {inter_str}"

                            consult = ConsultationHistory(
                                user_id=user.get("id"),
                                symptoms_reported=", ".join(form_data.get("new_symptoms", [])),
                                query_text=form_data.get("user_query") or "Symptom and medication analysis",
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
                        finally:
                            db.close()

                        # Transition immediately to the clean Results page without scrolling
                        st.session_state["consultation_view"] = "results"
                        st.rerun()

    # ---------------------------------------------------------
    # TAB: AUTOMATED CLINICAL ENTITY & RELATIONSHIP EXTRACTOR (OBJECTIVE 3)
    # ---------------------------------------------------------
    with app_tab_extract:
        st.subheader("📄 Document Based Entity & Relationship Extractor")
        st.markdown(
            "Upload a clinical document (**PDF** or **JPEG**) or paste raw unstructured clinical text / EHR notes. "
            "The system extracts the text and identifies **Diseases, Symptoms, Medications (with Dosages & Schedules), and Relationships**, "
            "with an optional Knowledge Graph generation."
        )

        uploaded_doc_pdf = st.file_uploader(
            "📎 Upload Clinical Document (PDF / JPEG - Optional):",
            type=["pdf", "jpg", "jpeg"],
            key="extract_tab_pdf_uploader"
        )
        if uploaded_doc_pdf is not None:
            from backend.graph.entity_extractor import clinical_entity_extractor
            try:
                extracted_pdf_str = clinical_entity_extractor.extract_text_from_document(uploaded_doc_pdf.getvalue(), uploaded_doc_pdf.name)
                if extracted_pdf_str:
                    st.session_state["sample_ehr_input"] = extracted_pdf_str
                    st.success(f"✅ Extracted text from `{uploaded_doc_pdf.name}` ({len(extracted_pdf_str)} characters).")
                else:
                    st.warning("⚠️ No readable text found in the uploaded document.")
            except Exception as e:
                st.error(f"Failed to read uploaded file: {e}")

        sample_clinical_text = (
            "Patient is a 58-year-old male with long-standing Hypertension and Type 2 Diabetes. "
            "He has been regularly managed on Lisinopril 10 mg morning and Metformin 500 mg morning and night. "
            "Patient presents today with acute Joint Pain, knee swelling, and high fever for 2 days. "
            "He was planning to take Ibuprofen 400 mg at noon for pain relief."
        )

        clinical_input = st.text_area(
            "Enter Unstructured Clinical Record or Reference Document Text:",
            value=st.session_state.get("sample_ehr_input", sample_clinical_text),
            height=150
        )

        if st.button("⚡ Extract Entities & Relationships Automatically", use_container_width=True):
            from backend.graph.entity_extractor import clinical_entity_extractor
            extracted = clinical_entity_extractor.extract_from_clinical_text(clinical_input)
            st.session_state["extracted_result"] = extracted
            st.session_state.pop("extracted_doc_graph_result", None)
            st.success(f"Extracted {extracted['entity_counts']['diseases_count']} Diseases, {extracted['entity_counts']['symptoms_count']} Symptoms, {extracted['entity_counts']['medications_count']} Medications, and {extracted['entity_counts']['relationships_count']} Relationships!")

        if "extracted_result" in st.session_state:
            ext = st.session_state["extracted_result"]
            c_d, c_s, c_m = st.columns(3)
            with c_d:
                st.markdown("#### 🏥 Extracted Diseases")
                for d in ext["extracted_entities"]["diseases"]:
                    st.markdown(f"- **{d}**")
            with c_s:
                st.markdown("#### ⚠️ Extracted Symptoms")
                for s in ext["extracted_entities"]["symptoms"]:
                    st.markdown(f"- **{s}**")
            with c_m:
                st.markdown("#### 💊 Extracted Medications")
                for m in ext["extracted_entities"]["medications"]:
                    st.markdown(f"- **{m['name']}** (`{m['dosage']}` at `{m['timing']}`)")

            st.markdown("#### 🔗 Extracted Relational Links")
            st.dataframe(ext["extracted_relationships"], use_container_width=True)

            col_ex1, col_ex2 = st.columns(2)
            with col_ex1:
                if st.button("📥 Apply Extracted Data to Patient Intake", use_container_width=True):
                    st.session_state["has_prior_disease"] = "Yes" if ext["extracted_entities"]["diseases"] else "No"
                    st.session_state["selected_diseases"] = ext["extracted_entities"]["diseases"]
                    st.session_state["current_meds_list"] = [
                        m for m in ext["extracted_entities"]["medications"] if m.get("name", "").lower() not in ["ibuprofen", "aspirin", "naproxen"]
                    ]
                    st.success("Extracted patient context applied to consultation! Switch to '🩺 New Clinical Consultation' tab to view or analyze.")

            with col_ex2:
                if st.button("🕸️ Analyze & Generate Knowledge Graph (Optional)", type="primary", use_container_width=True):
                    ent = ext["extracted_entities"]
                    doc_meds = [
                        m for m in ent.get("medications", [])
                        if m.get("name", "").lower() not in ["ibuprofen", "aspirin", "naproxen"]
                    ]
                    planned_med = next(
                        (m for m in ent.get("medications", []) if m.get("name", "").lower() in ["ibuprofen", "aspirin", "naproxen"]),
                        None
                    )
                    with st.spinner("Generating Knowledge Graph from clinical document..."):
                        doc_res = graph_rag_engine.analyze_patient_case(
                            patient_name=user.get("full_name"),
                            existing_diseases=ent.get("diseases", []),
                            current_medications=doc_meds,
                            new_symptoms=ent.get("symptoms", []) or ["General Malaise"],
                            user_query=f"Analyze clinical document:\n{clinical_input[:1000]}",
                            entered_symptom_medication=planned_med,
                            custom_api_key=custom_key.strip() if custom_key else None,
                            llm_provider=selected_provider
                        )
                        st.session_state["extracted_doc_graph_result"] = doc_res

            if "extracted_doc_graph_result" in st.session_state:
                st.markdown("---")
                doc_res = st.session_state["extracted_doc_graph_result"]
                g_tab, r_tab = st.tabs(["🕸️ Document Knowledge Graph", "📋 Document Clinical Report"])
                with g_tab:
                    render_graph_view(doc_res["graph_html"], doc_res["graph_data"])
                with r_tab:
                    render_clinical_report_view(doc_res)

    # ---------------------------------------------------------
    # TAB: PERFORMANCE & ACCURACY EVALUATION (METHODOLOGY STEP 7)
    # ---------------------------------------------------------
    with app_tab_eval:
        render_evaluation_view()

    # ---------------------------------------------------------
    # TAB 3: CONSULTATION HISTORY
    # ---------------------------------------------------------
    with app_tab3:
        render_history_view(user.get("id"))

# Support direct execution via `python frontend/app.py`
if __name__ == "__main__":
    if not st.runtime.exists():
        import streamlit.web.cli as stcli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.port=8501"]
        sys.exit(stcli.main())
