import sys
from pathlib import Path

# Ensure project root is in sys.path so imports resolve regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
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
from backend.rag.graph_rag_engine import graph_rag_engine
from backend.graph.knowledge_graph import knowledge_graph
from backend.graph.visualizer import generate_interactive_graph_html
from backend.database.session import init_db

# Initialize database
init_db()

# Apply styling
st.markdown(get_custom_css(), unsafe_allow_html=True)

# -------------------------------------------------------------
# SIDEBAR
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏥 Healthcare Graph RAG")
    st.caption("Relational & Connected Medical Decision Support")

    # User Profile card if logged in
    user = st.session_state.get("user")
    if user:
        st.markdown(
            f"""
            <div style="background:#1e293b; padding:12px 16px; border-radius:10px; border:1px solid #334155; margin-bottom:12px;">
              <div style="font-size:12px; color:#94a3b8; text-transform:uppercase; font-weight:700;">Active Patient Profile</div>
              <div style="font-size:16px; font-weight:700; color:#38bdf8;">👤 {user.get('full_name')}</div>
              <div style="font-size:12px; color:#cbd5e1;">Age: {user.get('age', 'N/A')} | Gender: {user.get('gender', 'N/A')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )
        if st.button("🚪 Sign Out", use_container_width=True):
            st.session_state.clear()
            st.rerun()
    else:
        st.info("👋 Please Sign In or Register to access personalized consultations and medical graph history.")

    st.markdown("---")
    st.markdown("### 🧠 LLM Model Settings")
    llm_provider_choice = st.selectbox(
        "Select LLM Reasoning Engine:",
        options=[
            "OpenAI (GPT-4o-mini)",
            "Google Gemini (Gemini 2.5 Flash)",
            "DeepSeek-R1 (Clinical Reasoning Specialist)",
            "BioMistral / BioGPT (Biomedical Foundation LLM)",
            "Auto (Best Available)"
        ],
        index=0
    )
    provider_map = {
        "OpenAI (GPT-4o-mini)": "openai",
        "Google Gemini (Gemini 2.5 Flash)": "gemini",
        "DeepSeek-R1 (Clinical Reasoning Specialist)": "deepseek",
        "BioMistral / BioGPT (Biomedical Foundation LLM)": "biogpt",
        "Auto (Best Available)": "auto"
    }
    selected_provider = provider_map[llm_provider_choice]

    # Model Profile info card in sidebar
    model_profiles = {
        "openai": {
            "title": "OpenAI GPT-4o-mini",
            "tag": "Instruction-Tuned CoT",
            "desc": "Trained on clinical protocol guidelines and conversational reasoning. Produces structured decision trees and step-by-step chain-of-thought.",
            "color": "#10a37f"
        },
        "gemini": {
            "title": "Google Gemini 2.5 Flash",
            "tag": "Multimodal & Literature Synthesis",
            "desc": "Trained on scientific corpora and multi-system medical literature. Focuses on cardio-renal axes and grounded monograph citations.",
            "color": "#1a73e8"
        },
        "deepseek": {
            "title": "DeepSeek-R1 Clinical Specialist",
            "tag": "RL Reasoning (<clinical_thinking>)",
            "desc": "Trained with deep reinforcement learning on biochemical pathology, receptor kinetics, and molecular contraindications.",
            "color": "#7c3aed"
        },
        "biogpt": {
            "title": "BioMistral / BioGPT Foundation",
            "tag": "MeSH & ATC Biomedical Ontologies",
            "desc": "Domain-adapted on PubMed and UMLS knowledge graphs. Emphasizes formal ontological triples and WHO formulary codes.",
            "color": "#059669"
        },
        "auto": {
            "title": "Auto-Select Engine",
            "tag": "Dynamic Triage",
            "desc": "Automatically selects the best-fit model architecture based on symptom complexity and active API credentials.",
            "color": "#38bdf8"
        }
    }
    m_info = model_profiles.get(selected_provider, model_profiles["openai"])
    st.markdown(
        f"""
        <div style="background: rgba(15, 23, 42, 0.7); border-left: 4px solid {m_info['color']}; border-radius: 8px; padding: 10px 14px; margin: 10px 0 14px 0; font-size: 12px;">
          <div style="font-weight: 700; color: {m_info['color']}; text-transform: uppercase;">{m_info['title']}</div>
          <div style="color: #94a3b8; margin: 2px 0 6px 0; font-style: italic;">{m_info['tag']}</div>
          <div style="color: #cbd5e1; line-height: 1.4;">{m_info['desc']}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    custom_key = st.text_input(
        "API Key (Optional / Overrides .env):",
        type="password",
        value=st.session_state.get("custom_llm_api_key", ""),
        help="Optional: Enter OpenAI (sk-...) or Gemini (AIza...) key to invoke cloud API. If left empty, the system runs the model's authentic dedicated clinical reasoning engine locally."
    )
    st.session_state["custom_llm_api_key"] = custom_key

    st.markdown("---")
    st.markdown("### 💡 About Graph RAG")
    st.caption(
        "Vector search alone finds similar text but misses dependencies between symptoms, pre-existing diseases, "
        "and active medications. Graph RAG connects them to verify drug safety, dosages, and administration timings."
    )

# -------------------------------------------------------------
# MAIN APP BODY
# -------------------------------------------------------------
if not st.session_state.get("user"):
    render_auth_view()
else:
    user = st.session_state["user"]
    
    app_tab1, app_tab_extract, app_tab2, app_tab3, app_tab4 = st.tabs([
        "🩺 New Clinical Consultation",
        "📄 Auto-Extract from Clinical Documents",
        "🕸️ Explore Master Knowledge Graph",
        "🕒 Consultation History",
        "ℹ️ System Architecture & Workflow"
    ])

    # ---------------------------------------------------------
    # TAB 1: NEW CONSULTATION & GRAPH RAG
    # ---------------------------------------------------------
    with app_tab1:
        st.subheader(f"Patient Consultation: {user.get('full_name')}")
        
        form_data = render_patient_intake_form()

        if form_data["analyze_clicked"]:
            if not form_data["new_symptoms"]:
                st.warning("⚠️ Please select or type at least one new symptom to analyze.")
            else:
                with st.spinner("Prompting LLM Model to construct RAG Knowledge Graph and cross-examine contraindications..."):
                    result = graph_rag_engine.analyze_patient_case(
                        patient_name=user.get("full_name"),
                        existing_diseases=form_data["existing_diseases"],
                        current_medications=form_data["current_medications"],
                        new_symptoms=form_data["new_symptoms"],
                        user_query=form_data["user_query"],
                        entered_symptom_medication=form_data.get("entered_symptom_medication"),
                        custom_api_key=custom_key.strip() if custom_key else None,
                        llm_provider=selected_provider
                    )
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

        # Display results if available
        if "last_analysis_result" in st.session_state:
            res = st.session_state["last_analysis_result"]
            meta = res.get("model_metadata", {})
            m_color = meta.get("badge_color", "#38bdf8")
            
            st.markdown("---")
            st.markdown("## 📊 LLM Graph RAG Judgment & Analysis Results")
            
            # Prominent Model Verification Card
            st.markdown(
                f"""
                <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.9) 100%); border: 1px solid {m_color}; border-left: 6px solid {m_color}; border-radius: 10px; padding: 14px 20px; margin-bottom: 18px; box-shadow: 0 4px 12px rgba(0,0,0,0.25);">
                  <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <span style="font-size: 16px; font-weight: 800; color: #ffffff;">🧠 Active LLM Engine: <span style="color: {m_color};">{res.get('llm_provider', 'Clinical LLM')}</span></span>
                    <span style="background: {m_color}; color: #ffffff; padding: 3px 12px; border-radius: 20px; font-size: 12px; font-weight: 700; text-transform: uppercase;">{meta.get('name', 'Clinical Model')}</span>
                  </div>
                  <div style="margin-top: 8px; font-size: 13px; color: #cbd5e1; display: flex; flex-direction: column; gap: 4px;">
                    <div><strong>Model Architecture:</strong> <span style="color: #94a3b8;">{meta.get('architecture', 'Transformer Reasoning Core')}</span></div>
                    <div><strong>Training Paradigm:</strong> <span style="color: #94a3b8;">{meta.get('training_data', 'Biomedical Protocols & Clinical Knowledge Graphs')}</span></div>
                    <div><strong>Clinical Reasoning Focus:</strong> <span style="color: #38bdf8;">{meta.get('focus', 'Differential diagnosis, multi-hop safety traversal, and chronopharmacology')}</span></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            view_tab_graph, view_tab_report = st.tabs(["🕸️ LLM-Generated Knowledge Graph Judgment", "📋 LLM Clinical Prescriptions & Report"])

            with view_tab_graph:
                render_graph_view(res["graph_html"], res["graph_data"])

            with view_tab_report:
                render_clinical_report_view(res)

    # ---------------------------------------------------------
    # TAB: AUTOMATED CLINICAL ENTITY & RELATIONSHIP EXTRACTOR (OBJECTIVE 3)
    # ---------------------------------------------------------
    with app_tab_extract:
        st.subheader("📄 Automated Medical Entity & Relationship Extractor (Objective 3)")
        st.markdown(
            "Paste raw unstructured clinical text, patient electronic health records (EHR), or medical reference monographs. "
            "The system automatically parses and identifies **Diseases, Symptoms, Medications (with Dosages & Schedules), and Relationships**."
        )

        sample_clinical_text = (
            "Patient is a 58-year-old male with long-standing Hypertension and Type 2 Diabetes. "
            "He has been regularly managed on Lisinopril 10 mg morning and Metformin 500 mg morning and night. "
            "Patient presents today with acute Joint Pain, knee swelling, and high fever for 2 days. "
            "He was planning to take Ibuprofen 400 mg at noon for pain relief."
        )

        clinical_input = st.text_area(
            "Enter Unstructured Clinical Record or Reference Document Text:",
            value=st.session_state.get("sample_ehr_input", sample_clinical_text),
            height=130
        )

        if st.button("⚡ Extract Entities & Relationships Automatically", use_container_width=True):
            from backend.graph.entity_extractor import clinical_entity_extractor
            extracted = clinical_entity_extractor.extract_from_clinical_text(clinical_input)
            st.session_state["extracted_result"] = extracted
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

            if st.button("📥 Apply Extracted Data to Patient Intake"):
                st.session_state["has_prior_disease"] = "Yes" if ext["extracted_entities"]["diseases"] else "No"
                st.session_state["selected_diseases"] = ext["extracted_entities"]["diseases"]
                st.session_state["current_meds_list"] = [
                    m for m in ext["extracted_entities"]["medications"] if m.get("name", "").lower() not in ["ibuprofen", "aspirin", "naproxen"]
                ]
                st.success("Extracted patient context applied to consultation! Switch to '🩺 New Clinical Consultation' tab to view or analyze.")

    # ---------------------------------------------------------
    # TAB 2: MASTER KNOWLEDGE GRAPH EXPLORER
    # ---------------------------------------------------------
    with app_tab2:
        st.subheader("Master Healthcare Knowledge Graph")
        st.write("Browse the interconnected ontology of medical diseases, symptoms, medications, risk factors, and safety rules.")

        kg_data = {
            "nodes": [
                {
                    "id": n,
                    "label": n,
                    "color": knowledge_graph.graph.nodes[n].get("color", "#3498db"),
                    "group": knowledge_graph.graph.nodes[n].get("type", "Entity"),
                    "shape": knowledge_graph.graph.nodes[n].get("shape", "dot"),
                    "size": knowledge_graph.graph.nodes[n].get("size", 20),
                    "title": f"Type: {knowledge_graph.graph.nodes[n].get('type')}"
                }
                for n in knowledge_graph.graph.nodes()
            ],
            "edges": [
                {
                    "from": u,
                    "to": v,
                    "label": knowledge_graph.graph.edges[u, v, k].get("label", ""),
                    "color": {"color": knowledge_graph.graph.edges[u, v, k].get("color", "#95a5a6")},
                    "dashes": knowledge_graph.graph.edges[u, v, k].get("dashes", False),
                    "arrows": "to"
                }
                for u, v, k in knowledge_graph.graph.edges(keys=True)
            ]
        }
        master_html = generate_interactive_graph_html(kg_data, height="650px", title="Master Healthcare Knowledge Graph")
        import streamlit.components.v1 as components
        components.html(master_html, height=670, scrolling=False)

    # ---------------------------------------------------------
    # TAB 3: CONSULTATION HISTORY
    # ---------------------------------------------------------
    with app_tab3:
        render_history_view(user.get("id"))

    # ---------------------------------------------------------
    # TAB 4: SYSTEM ARCHITECTURE
    # ---------------------------------------------------------
    with app_tab4:
        st.subheader("System Architecture & Graph RAG Pipeline")
        st.markdown(
            """
            ### How Graph RAG Solves the Healthcare Retrieval Problem:
            1. **Intake of Patient History**: Before generating the graph, the system explicitly queries:
               - Any **pre-existing conditions** (or confirms NONE).
               - Any **active medications** currently being taken, with exact **dosage** (e.g., 500mg, 10mg) and **timing** (`Morning`, `Noon`, `Night`).
            2. **Intake of New Symptoms**: When new symptoms arise, traditional vector search only looks for similar words, whereas **Graph RAG**:
               - Traverses `(Symptom)-[:INDICATES]->(Disease)`.
               - Identifies candidate treatments `(Disease)-[:TREATED_BY]->(Medication)`.
            3. **Multi-Hop Safety Traversal (Drug-Disease & Drug-Drug)**:
               - Evaluates `(CandidateMedication)-[:CONTRAINDICATED_IN]->(PreExistingDisease)`.
               - Evaluates `(CandidateMedication)-[:INTERACTS_WITH]->(CurrentMedication)`.
               - Dynamically isolates and flags dangerous choices (e.g., Ibuprofen blocked in patients taking Lisinopril or with Peptic Ulcers).
            4. **Graph-Form AI Judgment**:
               - Renders the entire clinical case in an interactive knowledge graph.
               - Generates safe recommended medications, dosages, and exact schedules (`Morning`, `Noon`, `Night`).
               - Augments the answer using semantic retrieval from clinical monographs.
            """
        )
        
        st.markdown("#### Stack Implementation:")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                """
                **1. Core Frameworks:**
                - **FastAPI**: REST API backend (`/api/auth`, `/api/patient`, `/api/rag`)
                - **Streamlit**: Responsive interactive dashboard
                - **Python 3.15 + Git**
                """
            )
        with c2:
            st.markdown(
                """
                **2. Relational & Graph Databases:**
                - **PostgreSQL / SQLite**: User authentication, medical history, consultations
                - **Neo4j**: Official driver with Cypher queries & NetworkX embedded hybrid engine
                """
            )
        with c3:
            st.markdown(
                """
                **3. Vector DB & AI Intelligence:**
                - **Vector DB**: Cosine semantic monograph retrieval
                - **OpenAI / Gemini API**: Multi-turn clinical reasoning prompt
                - **Vis.js**: Interactive physics network visualizer
                """
            )

# Support direct execution via `python frontend/app.py`
if __name__ == "__main__":
    if not st.runtime.exists():
        import streamlit.web.cli as stcli
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), "--server.port=8501"]
        sys.exit(stcli.main())
