from streamlit.testing.v1 import AppTest

at = AppTest.from_file("frontend/app.py", default_timeout=30)
at.run()
assert not at.exception, f"Initial load exception: {at.exception}"

# 1. Before sign-in: LLM Model Settings should NOT be in sidebar
sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
assert "LLM Model Settings" not in sidebar_md, f"Found LLM Model Settings before sign-in: {sidebar_md}"
assert len(at.sidebar.selectbox) == 0, "Selectbox should not be in sidebar before sign-in"
print("[PASS] 1. Before sign-in: LLM Model Settings is hidden.")

# 2. Click Fast Login
fast_login_btns = [b for b in at.button if "Fast Login" in b.label]
assert fast_login_btns, "Fast Login button not found"
fast_login_btns[0].click().run()
assert not at.exception, f"After login exception: {at.exception}"

# Verify tabs
tab_labels = [t.label for t in at.tabs]
assert "ℹ️ System Methodology & Architecture" not in tab_labels, f"Methodology tab still exists: {tab_labels}"
print(f"[PASS] 2a. Methodology tab removed. Tabs: {tab_labels}")

# Verify sidebar now has Profile Details and LLM Model Settings
sidebar_md = " ".join(m.value for m in at.sidebar.markdown)
assert "LLM Model Settings" in sidebar_md, "LLM Model Settings missing after sign-in"
prof_btns = [b for b in at.sidebar.button if "Profile Details" in b.label]
assert prof_btns, "Profile Details button missing in sidebar"
print("[PASS] 2b. Sidebar shows Profile Details and LLM Model Settings after sign-in.")

# Verify starts from Pre-Existing Disease
assert at.session_state["consultation_view"] == "intake"
assert at.session_state["intake_step"] == "pre_existing"
main_md = " ".join(m.value for m in at.markdown)
assert "Pre-Existing Disease" in main_md, "Did not start at Pre-Existing Disease"
print("[PASS] 2c. Starts from Pre-Existing Disease after sign-in.")

# 3. Click Profile Details
prof_btns[0].click().run()
assert not at.exception, f"Profile dialog exception: {at.exception}"
print("[PASS] 3. Profile Details dialog opened cleanly without errors.")

# 4. Select 'No' for Pre-Existing Disease
radio = [r for r in at.radio if "pre-existing" in r.label.lower()][0]
no_opt = [o for o in radio.options if o.startswith("No")][0]
radio.set_value(no_opt).run()
assert not at.exception, f"Selecting No exception: {at.exception}"
assert at.session_state["intake_step"] == "new_symptoms", f"Expected new_symptoms, got {at.session_state['intake_step']}"
main_md = " ".join(m.value for m in at.markdown)
assert "New Symptoms Currently Experiencing" in main_md, "Did not navigate to New Symptoms"
info_text = " ".join(i.value for i in at.info)
assert "disabled" in info_text.lower(), f"Disabled message not shown: {info_text}"
print("[PASS] 4. Selecting No disabled Pre-Existing Disease & Current Active Medications and navigated directly to New Symptoms.")

# 5. Click Proceed
proceed_btns = [b for b in at.button if "Proceed" in b.label]
assert proceed_btns, "Proceed button not found"
proceed_btns[0].click().run()
assert not at.exception, f"Proceed exception: {at.exception}"
assert at.session_state["consultation_view"] == "results", f"Expected results view, got {at.session_state['consultation_view']}"
main_md = " ".join(m.value for m in at.markdown)
assert "Clinical Judgment & Knowledge Graph Analysis" in main_md, "Results page not displayed"
assert "New Symptoms Currently Experiencing" not in main_md, "Intake form still visible above results!"
print("[PASS] 5. Clicking Proceed navigated directly to Results page without intake form/scrolling.")
