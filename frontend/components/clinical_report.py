import streamlit as st
from typing import Dict, Any

def render_clinical_report_view(result: Dict[str, Any]):
    """
    Renders the AI Clinical Judgment, Safe Medication Schedules,
    Contraindication Cross-Examination, and Vector Evidence.
    """
    candidate_diseases = result.get("candidate_diseases", [])
    safe_meds = result.get("recommended_medications", [])
    contraindications = result.get("contraindications", [])
    interactions = result.get("drug_interactions", [])

    st.markdown("### 📋 Clinical Judgment & Prescription Schedule")

    # -------------------------------------------------------------
    # 0. PATIENT-ENTERED SYMPTOM MEDICINE RISK EVALUATION
    # -------------------------------------------------------------
    entered_eval = result.get("entered_med_evaluation")
    if entered_eval:
        e_name = entered_eval.get("entered_name")
        e_dose = entered_eval.get("entered_dosage")
        e_time = entered_eval.get("entered_timing")
        e_risk = entered_eval.get("is_risk")
        e_level = entered_eval.get("risk_level", "SAFE")
        alt = entered_eval.get("best_alternative")

        if e_risk:
            alt_html = ""
            if alt:
                alt_html = f"""
                <div style="background: rgba(34, 197, 94, 0.15); border-left: 5px solid #22c55e; border: 1px solid #22c55e; border-radius: 8px; padding: 14px 18px; margin-top: 14px;">
                  <div style="font-size: 13px; text-transform: uppercase; color: #86efac; font-weight: 800;">🌟 Best Safe Alternative Recommended by Knowledge Graph</div>
                  <div style="font-size: 18px; font-weight: 700; color: #ffffff; margin: 4px 0;">💊 {alt.get('name')}</div>
                  <div style="color: #cbd5e1; font-size: 13px;">
                    <strong>Safe Prescribed Dosage:</strong> <code style="background:#0f172a; color:#38bdf8; padding:2px 8px; border-radius:4px;">{alt.get('dosage')}</code>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <strong>Optimal Timing:</strong> <span style="background:#0284c7; color:#ffffff; padding:2px 8px; border-radius:4px; font-weight:600;">{alt.get('timing')}</span>
                  </div>
                  <div style="color: #94a3b8; font-size: 13px; margin-top: 6px;"><strong>Guidance:</strong> {alt.get('instructions')}</div>
                  <div style="color: #86efac; font-size: 12px; margin-top: 4px;"><strong>Clinical Rationale:</strong> {alt.get('rationale')}</div>
                </div>
                """

            reasons_html = "<br>".join([f"• {r}" for r in entered_eval.get("reasons", [])])

            st.markdown(
                f"""
                <div style="background: rgba(220, 38, 38, 0.18); border: 2px solid #ef4444; border-radius: 12px; padding: 20px 24px; margin-bottom: 24px; box-shadow: 0 4px 14px rgba(239, 68, 68, 0.25);">
                  <div style="display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 13px; text-transform: uppercase; color: #fca5a5; font-weight: 800;">🚨 Patient Medicine Risk Alert</span>
                    <span style="background: #991b1b; color: #fee2e2; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 800;">{e_level} RISK DETECTED</span>
                  </div>
                  <div style="font-size: 22px; font-weight: 800; color: #ffffff; margin: 8px 0;">
                    Do NOT Take {e_name} ({e_dose} at {e_time})
                  </div>
                  <div style="color: #fecaca; font-size: 14px; margin-bottom: 12px;">
                    <strong>Why this is dangerous based on your medical graph:</strong><br>
                    {reasons_html}
                  </div>
                  {alt_html}
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div style="background: rgba(34, 197, 94, 0.15); border: 2px solid #22c55e; border-radius: 12px; padding: 18px 24px; margin-bottom: 24px; box-shadow: 0 4px 14px rgba(34, 197, 94, 0.2);">
                  <div style="font-size: 13px; text-transform: uppercase; color: #86efac; font-weight: 800;">✅ Patient Medicine Verified Safe</div>
                  <div style="font-size: 20px; font-weight: 800; color: #ffffff; margin: 6px 0;">
                    {e_name} ({e_dose} at {e_time}) is Safe to Take
                  </div>
                  <div style="color: #cbd5e1; font-size: 14px;">
                    No contraindications with your diagnosed diseases or active medications were found in the Knowledge Graph.
                  </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    elif safe_meds:
        med_items_html = "".join([
            f"<li style='margin-bottom:4px;'><strong>💊 {m.get('name')}</strong> "
            f"(<code style='background:#0f172a; color:#38bdf8; padding:1px 6px; border-radius:4px;'>{m.get('dosage')}</code> | {m.get('timing')}) "
            f"— <span style='color:#94a3b8;'>{m.get('for_disease')}</span></li>"
            for m in safe_meds
        ])
        st.markdown(
            f"""
            <div style="background: rgba(34, 197, 94, 0.15); border: 2px solid #22c55e; border-radius: 12px; padding: 18px 24px; margin-bottom: 24px; box-shadow: 0 4px 14px rgba(34, 197, 94, 0.2);">
              <div style="font-size: 13px; text-transform: uppercase; color: #86efac; font-weight: 800;">🌟 Suggested Medicines for Your Symptoms</div>
              <ul style="color: #ffffff; font-size: 15px; margin: 10px 0 4px 18px; padding: 0;">
                {med_items_html}
              </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Inferred Condition Banner
    if candidate_diseases:
        top_cand = candidate_diseases[0]
        score_val = float(top_cand.get('score', 0.85)) * 100.0

        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(30, 41, 59, 0.95) 100%); border: 1px solid #3b82f6; border-left: 6px solid #3b82f6; border-radius: 10px; padding: 18px 24px; margin-bottom: 20px;">
              <div style="font-size: 13px; text-transform: uppercase; color: #93c5fd; font-weight: 800;">Top Inferred Condition</div>
              <div style="font-size: 24px; font-weight: 800; color: #ffffff; margin: 4px 0;">{top_cand.get('disease')}</div>
              <div style="color: #cbd5e1; font-size: 14px;"><strong>Diagnostic Correlation:</strong> <span style="color: #38bdf8; font-weight: 700;">{score_val:.0f}% match</span> based on reported symptoms: <em>{', '.join(top_cand.get('matched_symptoms', []))}</em></div>
              <div style="color: #94a3b8; font-size: 13px; margin-top: 6px;">{top_cand.get('description')}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------------------------------------------------------------
    # CONTRAINDICATION & INTERACTION WARNINGS
    # -------------------------------------------------------------
    if contraindications or interactions:
        st.markdown("#### ⚠️ Clinical Safety Flags Detected by Graph Reasoning")
        if contraindications:
            for c in contraindications:
                st.markdown(
                    f"""
                    <div style="background: rgba(220, 38, 38, 0.15); border-left: 6px solid #ef4444; border: 1px solid #ef4444; border-radius: 8px; padding: 12px 18px; margin-bottom: 10px;">
                      <strong style="color: #f87171; font-size: 15px;">🚫 CONTRAINDICATION DETECTED: {c.get('medication')}</strong>
                      <div style="color: #fca5a5; font-size: 13px; margin-top: 3px;">
                        Medication <strong>{c.get('medication')}</strong> is strictly contraindicated in patient's pre-existing condition: <strong>{c.get('disease')}</strong>.
                      </div>
                      <div style="color: #e2e8f0; font-size: 12px; margin-top: 5px;"><em>Pharmacological mechanism:</em> {c.get('explanation')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        if interactions:
            for i in interactions:
                st.markdown(
                    f"""
                    <div style="background: rgba(234, 88, 12, 0.15); border-left: 6px solid #f97316; border: 1px solid #f97316; border-radius: 8px; padding: 12px 18px; margin-bottom: 10px;">
                      <strong style="color: #fb923c; font-size: 15px;">⚡ DRUG INTERACTION: {i.get('candidate_drug')} + {i.get('interacting_drug')}</strong>
                      <div style="color: #fdba74; font-size: 13px; margin-top: 3px;">
                        Co-administering <strong>{i.get('candidate_drug')}</strong> with patient's active drug <strong>{i.get('interacting_drug')}</strong> produces adverse interaction.
                      </div>
                      <div style="color: #e2e8f0; font-size: 12px; margin-top: 5px;"><em>Clinical effect:</em> {i.get('clinical_effect')}</div>
                      <div style="color: #6ee7b7; font-size: 12px; margin-top: 3px;"><strong>Safe Action:</strong> {i.get('recommendation')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    # -------------------------------------------------------------
    # SAFE RECOMMENDED MEDICATIONS WITH DOSAGE & TIMING
    # -------------------------------------------------------------
    st.markdown("#### ✅ Graph-Verified Safe Medications & Dosage Schedule")
    if safe_meds:
        st.write("Based on multi-hop graph traversal and contraindication screening, the following medications are safe for this patient:")
        for med in safe_meds:
            timing = med.get("timing", "Morning, Night")
            dosage = med.get("dosage", "Standard dose")
            instructions = med.get("instructions", "As directed")

            # Determine timing pills
            morn_active = "Morning" in timing
            noon_active = "Noon" in timing
            night_active = "Night" in timing

            st.markdown(
                f"""
                <div style="background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px 20px; margin-bottom: 14px; box-shadow: 0 4px 10px rgba(0,0,0,0.3);">
                  <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
                    <span style="font-size: 18px; font-weight: 700; color: #22c55e;">💊 {med.get('name')}</span>
                    <span style="background: #065f46; color: #a7f3d0; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600;">Verified Safe</span>
                  </div>
                  <div style="margin-top: 8px; color: #cbd5e1; font-size: 14px;">
                    <strong>Prescribed Dosage:</strong> <code style="background:#0f172a; color:#38bdf8; padding:2px 8px; border-radius:4px;">{dosage}</code>
                    &nbsp;&nbsp;|&nbsp;&nbsp;
                    <strong>Indication:</strong> {med.get('for_disease')}
                  </div>
                  <div style="margin-top: 10px; display: flex; gap: 8px; align-items: center;">
                    <span style="font-size: 13px; color: #94a3b8; font-weight: 600;">Schedule:</span>
                    <span style="background: {'#0284c7' if morn_active else '#334155'}; color: {'#ffffff' if morn_active else '#64748b'}; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;">🌅 Morning {'✓' if morn_active else ''}</span>
                    <span style="background: {'#0284c7' if noon_active else '#334155'}; color: {'#ffffff' if noon_active else '#64748b'}; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;">☀️ Noon {'✓' if noon_active else ''}</span>
                    <span style="background: {'#0284c7' if night_active else '#334155'}; color: {'#ffffff' if night_active else '#64748b'}; padding: 4px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;">🌙 Night {'✓' if night_active else ''}</span>
                  </div>
                  <div style="margin-top: 10px; color: #94a3b8; font-size: 13px;">
                    <strong>Instructions:</strong> {instructions}
                  </div>
                </div>
                """,
                unsafe_allow_html=True
            )
    else:
        st.info(
            "💡 **No specific medication is required for this condition.** "
            "Follow the personalized **Diet Plan**, **Exercise**, and **Foods / Things to Avoid** guidance below."
        )

    # -------------------------------------------------------------
    # LIFESTYLE, DIET PLAN, EXERCISE & THINGS/FOODS TO AVOID
    # -------------------------------------------------------------
    lifestyle = result.get("lifestyle_guidance", {})
    if lifestyle:
        st.markdown("---")
        st.markdown("#### 🥗 Diet Plan, Exercise & Things / Foods to Avoid")
        col_d, col_e, col_a = st.columns(3)

        with col_d:
            diet_items = "".join([f"<li style='margin-bottom:6px;'>{item}</li>" for item in lifestyle.get("diet_plan", [])])
            st.markdown(
                f"""
                <div style="background:#0f172a; border:1px solid #10b981; border-radius:10px; padding:14px 16px; height:100%;">
                  <div style="font-size:14px; font-weight:700; color:#34d399; margin-bottom:8px;">🥗 Recommended Diet Plan</div>
                  <ul style="color:#cbd5e1; font-size:13px; margin:0; padding-left:18px;">{diet_items}</ul>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_e:
            ex_items = "".join([f"<li style='margin-bottom:6px;'>{item}</li>" for item in lifestyle.get("exercise_plan", [])])
            st.markdown(
                f"""
                <div style="background:#0f172a; border:1px solid #38bdf8; border-radius:10px; padding:14px 16px; height:100%;">
                  <div style="font-size:14px; font-weight:700; color:#38bdf8; margin-bottom:8px;">🏃 Exercise & Activity</div>
                  <ul style="color:#cbd5e1; font-size:13px; margin:0; padding-left:18px;">{ex_items}</ul>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_a:
            avoid_items = "".join([f"<li style='margin-bottom:6px;'>{item}</li>" for item in lifestyle.get("foods_and_things_to_avoid", [])])
            st.markdown(
                f"""
                <div style="background:#0f172a; border:1px solid #ef4444; border-radius:10px; padding:14px 16px; height:100%;">
                  <div style="font-size:14px; font-weight:700; color:#f87171; margin-bottom:8px;">🚫 Foods & Things to Avoid</div>
                  <ul style="color:#cbd5e1; font-size:13px; margin:0; padding-left:18px;">{avoid_items}</ul>
                </div>
                """,
                unsafe_allow_html=True
            )
