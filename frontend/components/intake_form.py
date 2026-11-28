import streamlit as st
from typing import List, Dict, Any
from backend.graph.knowledge_graph import knowledge_graph

def render_patient_intake_form() -> Dict[str, Any]:
    """
    Renders the clinical intake form explicitly gathering:
    1. Pre-existing / already associated diseases (or confirmation of NONE)
    2. Current active medications with specified Dosage & Administration Time (Morning/Noon/Night)
    3. Newly developed symptoms
    4. Optional patient question
    """
    available_diseases = knowledge_graph.get_all_diseases()
    available_symptoms = knowledge_graph.get_all_symptoms()
    available_meds = knowledge_graph.get_all_medications()
    timing_options = ["Morning", "Noon", "Night", "Morning, Night", "Morning, Noon, Night", "As needed (SOS)"]

    st.markdown("### 📋 Patient Clinical History & Symptom Intake")
    st.info("💡 **Clinical Safety Protocol:** Our Knowledge Graph checks for drug-disease contraindications and drug-drug interactions against your specific disease history and current medication schedule.")

    # ---------------------------------------------------------
    # STEP 1: Pre-existing / Already Associated Diseases
    # ---------------------------------------------------------
    st.markdown("#### Step 1: Pre-Existing Disease History")
    st.write("Are you currently diagnosed with or suffering from any pre-existing medical condition?")

    has_prior = st.radio(
        "Select your pre-existing health status:",
        options=["No (I am NOT suffering from any pre-existing disease)", "Yes (I have already associated pre-existing condition(s))"],
        index=0 if st.session_state.get("has_prior_disease") != "Yes" else 1,
        key="prior_disease_radio"
    )

    selected_diseases: List[str] = []
    if "Yes" in has_prior:
        st.session_state["has_prior_disease"] = "Yes"
        safe_defaults = [d for d in st.session_state.get("selected_diseases", ["Hypertension"]) if d in available_diseases]
        selected_diseases = st.multiselect(
            "Select all diagnosed pre-existing diseases:",
            options=available_diseases,
            default=safe_defaults if safe_defaults else ([] if available_diseases else None),
            help="Select one or more conditions you currently manage."
        )
        custom_disease = st.text_input("Or enter other diagnosed condition (if not listed above):")
        if custom_disease and custom_disease.strip():
            selected_diseases.append(custom_disease.strip())
    else:
        st.session_state["has_prior_disease"] = "No"
        st.session_state["selected_diseases"] = []
        selected_diseases = []
        st.caption("✅ Patient confirmed no pre-existing chronic conditions.")

    # ---------------------------------------------------------
    # STEP 2: Current Medications, Dosages, & Administration Time
    # ---------------------------------------------------------
    st.markdown("---")
    st.markdown("#### Step 2: Current Active Medications & Administration Schedule")

    if "current_meds_list" not in st.session_state:
        st.session_state["current_meds_list"] = []

    if "Yes" in has_prior:
        st.write("Please specify the medications you are currently taking, along with the **exact dosage** and **timing** (`Morning`, `Noon`, `Night`):")
        
        # Display existing medications in list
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
                    st.markdown(f"Status: Active")
                with c5:
                    if st.button("🗑️", key=f"del_med_{i}"):
                        meds_to_remove.append(i)

        if meds_to_remove:
            for idx in sorted(meds_to_remove, reverse=True):
                st.session_state["current_meds_list"].pop(idx)
            st.rerun()

        # Input form to add a medication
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

                add_submit = st.form_submit_button("Save Medication to Profile")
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
    else:
        st.write("Since you reported no pre-existing conditions, do you take any regular daily medication or supplements?")
        take_any = st.checkbox("I take other regular medications / vitamins", value=False)
        if take_any:
            with st.form("add_supp_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    m_name = st.text_input("Medication Name:", placeholder="e.g. Multivitamin")
                with c2:
                    m_dose = st.text_input("Dosage:", placeholder="e.g. 1 tablet")
                with c3:
                    m_time = st.selectbox("Time:", options=timing_options)
                if st.form_submit_button("Add Medication"):
                    if m_name:
                        st.session_state["current_meds_list"].append({
                            "name": m_name,
                            "dosage": m_dose,
                            "timing": m_time,
                            "associated_disease": "General"
                        })
                        st.rerun()

    # ---------------------------------------------------------
    # STEP 3: New Symptoms & Clinical Query
    # ---------------------------------------------------------
    st.markdown("---")
    st.markdown("#### Step 3: New Symptoms Currently Experienced")
    st.write("What new symptoms have appeared that you need treatment for?")

    # Determine safe default symptoms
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

    # ---------------------------------------------------------
    # NEW FEATURE: Taking / Planning to take medicine for this new symptom?
    # ---------------------------------------------------------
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
        "Any specific question or concern for the LLM Clinical Specialist?",
        placeholder="e.g., Can I take Ibuprofen for this joint pain given my blood pressure medication?"
    )

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_clicked = st.button("🚀 Proceed & Generate Knowledge Graph Analysis", type="primary", use_container_width=True)

    return {
        "analyze_clicked": analyze_clicked,
        "existing_diseases": selected_diseases,
        "current_medications": st.session_state.get("current_meds_list", []),
        "new_symptoms": new_symptoms,
        "entered_symptom_medication": entered_symptom_med,
        "user_query": user_query
    }
