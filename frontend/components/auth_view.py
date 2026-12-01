import streamlit as st
from backend.database.session import SessionLocal
from backend.database.models import User
from backend.auth.security import hash_password, verify_password, create_access_token

def render_auth_view():
    st.markdown("### 🏥 Healthcare Graph RAG Portal")
    st.markdown(
        "Welcome! Traditional vector search finds matching documents but often overlooks intricate clinical connections "
        "between pre-existing diseases, active medications, dosage schedules, and new symptoms. "
        "Our **Graph RAG** engine bridges these connections to provide safe, interconnected medical insights."
    )

    auth_tab1, auth_tab2 = st.tabs(["🔐 Sign In to Patient Account", "📝 Register New Patient Account"])

    # --- TAB 1: LOGIN ---
    with auth_tab1:
        st.subheader("🔐 Patient Login")
        with st.form("login_form"):
            username = st.text_input("👤 Username or Patient ID", placeholder="e.g. john_doe")
            password = st.text_input("🔒 Password", type="password", placeholder="Enter password")
            submit = st.form_submit_button("🔑 Sign In")

            if submit:
                if not username or not password:
                    st.error("Please enter both username and password.")
                else:
                    db = SessionLocal()
                    try:
                        user = db.query(User).filter(User.username == username.strip().lower()).first()
                        if user and verify_password(password, user.password_hash):
                            token = create_access_token({"user_id": user.id, "sub": user.username})
                            st.session_state["user"] = {
                                "id": user.id,
                                "username": user.username,
                                "full_name": user.full_name,
                                "age": user.age,
                                "gender": user.gender,
                                "token": token
                            }
                            st.session_state["consultation_view"] = "intake"
                            st.session_state["intake_step"] = "pre_existing"
                            st.session_state["has_prior_disease"] = None
                            st.session_state["selected_diseases"] = []
                            st.session_state["current_meds_list"] = []
                            st.session_state.pop("prior_disease_radio", None)
                            st.session_state.pop("last_analysis_result", None)
                            st.session_state["just_signed_in"] = True
                            st.success(f"Welcome back, {user.full_name}!")
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")
                    finally:
                        db.close()

        # Demo Fast-Login Option for rapid testing
        st.markdown("---")
        st.markdown("**Quick Demo Access:**")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🚀 Fast Login as 'Patient with Hypertension'"):
                _auto_login_or_create("hypertension_patient", "Ajith Kumar", 52, "Male", "Hypertension", "Lisinopril", "10 mg", "Morning")
        with col2:
            if st.button("🚀 Fast Login as 'Patient with Peptic Ulcer'"):
                _auto_login_or_create("ulcer_patient", "Sarah Jenkins", 44, "Female", "Peptic Ulcer Disease", "Omeprazole", "20 mg", "Morning")

    # --- TAB 2: REGISTER ---
    with auth_tab2:
        st.subheader("📝 Create a New Patient Account")
        with st.form("register_form"):
            new_username = st.text_input("👤 Choose Username / Patient ID*", placeholder="e.g. ajith_k")
            new_full_name = st.text_input("🪪 Full Name*", placeholder="e.g. Ajith Kumar")
            new_password = st.text_input("🔒 Password*", type="password")
            new_password_confirm = st.text_input("🔒 Confirm Password*", type="password")
            
            c_age, c_gen = st.columns(2)
            with c_age:
                age = st.number_input("🎂 Age", min_value=1, max_value=120, value=35)
            with c_gen:
                gender = st.selectbox("⚧ Gender", ["Male", "Female", "Other", "Prefer not to say"])

            reg_submit = st.form_submit_button("✅ Create Account")

            if reg_submit:
                if not new_username or not new_full_name or not new_password:
                    st.error("Please fill in all required fields (*).")
                elif new_password != new_password_confirm:
                    st.error("Passwords do not match.")
                else:
                    db = SessionLocal()
                    try:
                        existing = db.query(User).filter(User.username == new_username.strip().lower()).first()
                        if existing:
                            st.error("This username is already registered. Please choose another or sign in.")
                        else:
                            hashed = hash_password(new_password)
                            new_user = User(
                                username=new_username.strip().lower(),
                                password_hash=hashed,
                                full_name=new_full_name.strip(),
                                age=age,
                                gender=gender
                            )
                            db.add(new_user)
                            db.commit()
                            db.refresh(new_user)

                            token = create_access_token({"user_id": new_user.id, "sub": new_user.username})
                            st.session_state["user"] = {
                                "id": new_user.id,
                                "username": new_user.username,
                                "full_name": new_user.full_name,
                                "age": new_user.age,
                                "gender": new_user.gender,
                                "token": token
                            }
                            st.session_state["consultation_view"] = "intake"
                            st.session_state["intake_step"] = "pre_existing"
                            st.session_state["has_prior_disease"] = None
                            st.session_state["selected_diseases"] = []
                            st.session_state["current_meds_list"] = []
                            st.session_state.pop("prior_disease_radio", None)
                            st.session_state.pop("last_analysis_result", None)
                            st.session_state["just_signed_in"] = True
                            st.success(f"Account successfully created! Welcome, {new_full_name}!")
                            st.rerun()
                    finally:
                        db.close()

def _auto_login_or_create(username: str, full_name: str, age: int, gender: str, default_disease: str, default_med: str, dosage: str, timing: str):
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == username).first()
        if not user:
            hashed = hash_password("demo12345")
            user = User(
                username=username,
                password_hash=hashed,
                full_name=full_name,
                age=age,
                gender=gender
            )
            db.add(user)
            db.commit()
            db.refresh(user)

        token = create_access_token({"user_id": user.id, "sub": user.username})
        st.session_state["user"] = {
            "id": user.id,
            "username": user.username,
            "full_name": user.full_name,
            "age": user.age,
            "gender": user.gender,
            "token": token
        }
        # Prepopulate demo medical state
        st.session_state["has_prior_disease"] = "Yes"
        st.session_state["selected_diseases"] = [default_disease]
        st.session_state["current_meds_list"] = [{
            "name": default_med,
            "dosage": dosage,
            "timing": timing,
            "associated_disease": default_disease
        }]
        st.session_state["consultation_view"] = "intake"
        st.session_state["intake_step"] = "pre_existing"
        st.session_state.pop("prior_disease_radio", None)
        st.session_state.pop("last_analysis_result", None)
        st.session_state["just_signed_in"] = True
        st.success(f"Logged in as {full_name}")
        st.rerun()
    finally:
        db.close()
