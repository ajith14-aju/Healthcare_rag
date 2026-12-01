import streamlit as st
import streamlit.components.v1 as components
from typing import List, Dict, Any
from backend.graph.knowledge_graph import knowledge_graph


def render_patient_intake_form() -> Dict[str, Any]:
    """
    Renders the step-based clinical intake flow:
    1. Pre-Existing Disease & Current Active Medications (disabled & skipped if 'No')
    2. New Symptoms Currently Experiencing -> Proceed to Knowledge Graph Analysis
    """
    available_diseases = knowledge_graph.get_all_diseases()
    available_symptoms = knowledge_graph.get_all_symptoms()
    available_meds = knowledge_graph.get_all_medications()
    timing_options = ["Morning", "Noon", "Night", "Morning, Night", "Morning, Noon, Night", "As needed (SOS)"]

    if "intake_step" not in st.session_state:
        st.session_state["intake_step"] = "pre_existing"
    if "selected_diseases" not in st.session_state:
        st.session_state["selected_diseases"] = []
    if "current_meds_list" not in st.session_state:
        st.session_state["current_meds_list"] = []

    # ---------------------------------------------------------
    # STEP 1: Pre-Existing Disease & Current Active Medications
    # ---------------------------------------------------------
    if st.session_state["intake_step"] == "pre_existing":
        st.markdown("#### 🏥 Pre-Existing Disease")
        st.write("Are you currently diagnosed with or suffering from any pre-existing medical condition?")

        prior_options = [
            "-- Select --",
            "No (I am NOT suffering from any pre-existing disease)",
            "Yes (I have already associated pre-existing condition(s))"
        ]
        saved_prior = st.session_state.get("has_prior_disease")
        default_idx = 2 if saved_prior == "Yes" else (1 if saved_prior == "No" else 0)

        has_prior = st.radio(
            "🩺 Select your pre-existing health status:",
            options=prior_options,
            index=default_idx,
            key="prior_disease_radio"
        )

        # If patient has NO pre-existing disease -> disable Pre-Existing Disease & Current Active Medications and navigate directly to New Symptoms
        if has_prior.startswith("No"):
            st.session_state["has_prior_disease"] = "No"
            st.session_state["selected_diseases"] = []
            st.session_state["current_meds_list"] = []
            st.session_state["intake_step"] = "new_symptoms"
            st.session_state["scroll_to_top_intake"] = True
            st.rerun()

        elif has_prior.startswith("Yes"):
            st.session_state["has_prior_disease"] = "Yes"
            safe_defaults = [d for d in st.session_state.get("selected_diseases", []) if d in available_diseases]
            selected_diseases = st.multiselect(
                "Select all diagnosed pre-existing diseases:",
                options=available_diseases,
                default=safe_defaults,
                help="Select one or more conditions you currently manage."
            )
            custom_disease = st.text_input("Or enter other diagnosed condition (if not listed above):")
            if custom_disease and custom_disease.strip():
                selected_diseases.append(custom_disease.strip())
            st.session_state["selected_diseases"] = selected_diseases

            # Current Active Medications & Administration Schedule
            st.markdown("---")
            st.markdown("#### 💊 Current Active Medications & Administration Schedule")
            st.write("Please specify the medications you are currently taking, along with the **exact dosage** and **timing** (`Morning`, `Noon`, `Night`):")

            meds_to_remove = []
            for i, med in enumerate(st.session_state["current_meds_list"]):
                with st.container():
                    c1, c2, c3, c4, c5 = st.columns([3, 2, 2, 2, 1])
                    with c1:
                        st.markdown(f"**💊 {med.get('name')}**")
                        if med.get("associated_disease"):
                            st.caption(f"For: {med.get('associated_disease')}")
                    with c2:
                        st.markdown(f"Dosage: `{med.get('dosage')}`")
                    with c3:
                        st.markdown(f"Time: `{med.get('timing')}`")
                    with c4:
                        st.markdown("Status: Active")
                    with c5:
                        if st.button("🗑️", key=f"del_med_{i}"):
                            meds_to_remove.append(i)

            if meds_to_remove:
                for idx in sorted(meds_to_remove, reverse=True):
                    st.session_state["current_meds_list"].pop(idx)
                st.rerun()

            with st.expander("➕ Add Current Medication to Schedule", expanded=len(st.session_state["current_meds_list"]) == 0):
                with st.form("add_med_form"):
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        new_med_name = st.selectbox("Select Medication or type below:", options=["-- Choose from list --"] + available_meds)
                        custom_med_name = st.text_input("Or enter medication name:")
                    with col_m2:
                        associated_dis = st.selectbox("Associated with Condition:", options=["General"] + selected_diseases)

                    col_d, col_t = st.columns(2)
                    with col_d:
                        med_dosage = st.text_input("Dosage (e.g., 500 mg, 10 mg, 2 puffs, 1 tablet):", value="10 mg")
                    with col_t:
                        med_timing = st.selectbox("Administration Time:", options=timing_options, index=0)

                    add_submit = st.form_submit_button("💾 Save Medication to Profile")
                    if add_submit:
                        final_name = custom_med_name.strip() if custom_med_name else (new_med_name if new_med_name != "-- Choose from list --" else "")
                        if not final_name:
                            st.error("Please provide a medication name.")
                        else:
                            st.session_state["current_meds_list"].append({
                                "name": final_name,
                                "dosage": med_dosage.strip(),
                                "timing": med_timing,
                                "associated_disease": associated_dis
                            })
                            st.success(f"Added {final_name} ({med_dosage}, {med_timing}) to active medication schedule.")
                            st.rerun()

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("➡️ Next: New Symptoms", type="primary", use_container_width=True):
                st.session_state["intake_step"] = "new_symptoms"
                st.session_state["scroll_to_top_intake"] = True
                st.rerun()

        else:
            # Waiting for user to choose Yes / No; keep Current Active Medications disabled
            st.markdown("---")
            st.markdown("#### 💊 Current Active Medications & Administration Schedule")
            st.caption("🔒 Select **Yes** or **No** above. If you have no pre-existing diseases, this step will be disabled and you will be taken directly to **New Symptoms**.")

        return {
            "analyze_clicked": False,
            "existing_diseases": st.session_state.get("selected_diseases", []),
            "current_medications": st.session_state.get("current_meds_list", []),
            "new_symptoms": [],
            "entered_symptom_medication": None,
            "user_query": ""
        }

    # ---------------------------------------------------------
    # STEP 2: New Symptoms Currently Experiencing
    # ---------------------------------------------------------
    if st.session_state.pop("scroll_to_top_intake", False):
        components.html(
            "<script>window.parent.document.querySelector('section.main')?.scrollTo({top: 0, behavior: 'instant'});</script>",
            height=0
        )

    selected_diseases = st.session_state.get("selected_diseases", [])
    has_prior_status = st.session_state.get("has_prior_disease", "No")

    top_l, top_r = st.columns([4, 1.5])
    with top_l:
        st.markdown("#### ⚠️ New Symptoms Currently Experiencing")
    with top_r:
        if st.button("⬅️ Back to Pre-Existing Disease", use_container_width=True, key="back_to_pre_existing_btn"):
            if has_prior_status == "No":
                st.session_state["has_prior_disease"] = None
                st.session_state.pop("prior_disease_radio", None)
            st.session_state["intake_step"] = "pre_existing"
            st.rerun()

    if has_prior_status == "No":
        st.info("🚫 **Pre-Existing Disease** and **Current Active Medications & Administration Schedule** are disabled (No pre-existing conditions).")
    else:
        dis_str = ", ".join(selected_diseases) if selected_diseases else "None specified"
        meds_str = ", ".join([f"{m.get('name')} ({m.get('dosage')})" for m in st.session_state.get("current_meds_list", [])]) or "None"
        st.caption(f"📋 **Pre-Existing Diseases:** {dis_str} | **Active Medications:** {meds_str}")

    st.write("What new symptoms have appeared that you need treatment for?")

    candidate_syms = ["Joint Pain", "Knee Swelling"] if "Hypertension" in selected_diseases else ["Severe Headache"]
    safe_sym_defaults = [s for s in candidate_syms if s in available_symptoms]

    new_symptoms = st.multiselect(
        "Select your new symptoms:",
        options=available_symptoms,
        default=safe_sym_defaults,
        help="Choose one or more symptoms you are currently experiencing."
    )
    custom_symptom = st.text_input("Or type other symptom (if not listed above):")
    if custom_symptom and custom_symptom.strip():
        new_symptoms.append(custom_symptom.strip())

    # Medicine Taken / Planned for New Symptoms
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### 💊 Medicine Taken / Planned for These New Symptoms")
    st.caption("Tell us if you are taking or planning to take a medicine for this symptom. Our Knowledge Graph will check if it is safe or a high risk, and suggest the best alternative!")

    has_symptom_med = st.checkbox(
        "I am taking or planning to take a specific medicine for these new symptoms",
        value=True if ("Hypertension" in selected_diseases or "Peptic Ulcer Disease" in selected_diseases) else False,
        help="Check this if you took or intend to take an over-the-counter or prescription drug for this symptom."
    )

    entered_symptom_med = None
    if has_symptom_med:
        col_sm1, col_sm2 = st.columns(2)
        with col_sm1:
            sel_symptom_med = st.selectbox(
                "Select Medicine:",
                options=["-- Select from common medicines --"] + available_meds,
                index=available_meds.index("Ibuprofen") + 1 if "Ibuprofen" in available_meds else 0
            )
            custom_symptom_med = st.text_input("Or enter exact medicine name:", placeholder="e.g. Ibuprofen, Aspirin, Naproxen, Paracetamol")
        with col_sm2:
            symptom_med_dosage = st.text_input("Dosage of this medicine:", value="400 mg", placeholder="e.g. 400 mg, 500 mg, 1 tablet")
            symptom_med_timing = st.selectbox("Administration Time:", options=timing_options, index=1)

        final_symptom_med_name = custom_symptom_med.strip() if custom_symptom_med.strip() else (sel_symptom_med if sel_symptom_med != "-- Select from common medicines --" else "")
        if final_symptom_med_name:
            entered_symptom_med = {
                "name": final_symptom_med_name,
                "dosage": symptom_med_dosage.strip(),
                "timing": symptom_med_timing
            }

    st.markdown("<br>", unsafe_allow_html=True)
    user_query = st.text_input(
        "💬 Any specific question or concern for the LLM Clinical Specialist?",
        placeholder="e.g., Can I take Ibuprofen for this joint pain given my blood pressure medication?"
    )

    # Optional Clinical Document Upload & Extraction (PDF or JPEG)
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("##### 📄 Clinical Document Upload (Optional PDF / JPEG)")
    st.caption("Optionally upload a clinical document (PDF or JPEG). The system will extract its text and analyze it only if you choose to include it.")
    uploaded_pdf = st.file_uploader(
        "📎 Upload Clinical Document (PDF / JPEG - Optional):",
        type=["pdf", "jpg", "jpeg"],
        key="intake_pdf_uploader"
    )

    merged_diseases = list(selected_diseases)
    merged_meds = list(st.session_state.get("current_meds_list", []))
    merged_symptoms = list(new_symptoms)
    pdf_extracted_text = ""

    if uploaded_pdf is not None:
        from backend.graph.entity_extractor import clinical_entity_extractor
        try:
            pdf_extracted_text = clinical_entity_extractor.extract_text_from_document(uploaded_pdf.getvalue(), uploaded_pdf.name)
            if pdf_extracted_text:
                st.success(f"✅ Extracted {len(pdf_extracted_text)} characters from `{uploaded_pdf.name}`.")
                with st.expander("👁️ Preview Extracted Document Text"):
                    st.text(pdf_extracted_text[:3000])

                analyze_pdf = st.checkbox(
                    "🔍 Analyze this uploaded document and include its entities in the Knowledge Graph (Optional)",
                    value=True,
                    key="analyze_uploaded_pdf_cb"
                )
                if analyze_pdf:
                    pdf_entities = clinical_entity_extractor.extract_from_clinical_text(pdf_extracted_text)
                    ent = pdf_entities.get("extracted_entities", {})
                    for d in ent.get("diseases", []):
                        if d not in merged_diseases:
                            merged_diseases.append(d)
                    for s in ent.get("symptoms", []):
                        if s not in merged_symptoms:
                            merged_symptoms.append(s)
                    existing_med_names = {m.get("name", "").lower() for m in merged_meds}
                    for m in ent.get("medications", []):
                        if m.get("name", "").lower() not in existing_med_names:
                            merged_meds.append(m)
                            existing_med_names.add(m.get("name", "").lower())

                    st.info(
                        f"🔍 **Document Findings Queued for Graph:** "
                        f"{len(ent.get('diseases', []))} Diseases, "
                        f"{len(ent.get('symptoms', []))} Symptoms, "
                        f"{len(ent.get('medications', []))} Medications."
                    )
                    doc_summary = f"[Clinical Document ({uploaded_pdf.name})]: {pdf_extracted_text[:800]}"
                    user_query = f"{user_query}\n{doc_summary}".strip() if user_query else doc_summary
            else:
                st.warning("⚠️ No readable text found in the uploaded document.")
        except Exception as e:
            st.error(f"Could not read uploaded file: {e}")

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_clicked = st.button("🚀 Proceed & Generate Knowledge Graph Analysis", type="primary", use_container_width=True)

    return {
        "analyze_clicked": analyze_clicked,
        "existing_diseases": merged_diseases,
        "current_medications": merged_meds,
        "new_symptoms": merged_symptoms,
        "entered_symptom_medication": entered_symptom_med,
        "user_query": user_query,
        "uploaded_pdf_text": pdf_extracted_text
    }
