import streamlit as st


def render_evaluation_view():
    st.markdown("### 📈 Performance & Accuracy Evaluation")
    st.markdown(
        "Live evaluation of **model confidence, graph coverage, response latency, and safety accuracy** "
        "based on the current consultation information you provided."
    )

    last_res = st.session_state.get("last_analysis_result")
    last_lat_ms = st.session_state.get("last_analysis_latency_ms")

    st.markdown("#### 🩺 Current Consultation Evaluation")
    if not last_res:
        st.info(
            "No active consultation found yet. Submit a consultation in **🩺 New Clinical Consultation** "
            "to view live performance and accuracy metrics for your entered data."
        )
        return

    graph_data = last_res.get("graph_data") or {}
    node_count = len(graph_data.get("nodes", []))
    edge_count = len(graph_data.get("edges", []))
    contra_count = len(last_res.get("contraindications", []))
    inter_count = len(last_res.get("drug_interactions", []))
    entered_eval = last_res.get("entered_med_evaluation") or {}
    has_entered_med = bool(entered_eval.get("entered_name"))
    detected_risk = bool(entered_eval.get("is_risk", False))
    best_alt = (entered_eval.get("best_alternative") or {}).get("name", "N/A")

    k1, k2, k3 = st.columns(3)
    with k1:
        lat_display = f"{last_lat_ms:.1f} ms" if last_lat_ms is not None else "—"
        st.markdown(
            f"""
            <div style="background:#ffffff; padding:16px; border-radius:10px; border:1px solid #cbd5e1; text-align:center;">
              <div style="font-size:12px; color:#475569; text-transform:uppercase; font-weight:700;">⚡ Consultation Latency</div>
              <div style="font-size:28px; font-weight:800; color:#d97706; margin:6px 0;">{lat_display}</div>
              <div style="font-size:11px; color:#334155;">End-to-end Graph RAG time</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div style="background:#ffffff; padding:16px; border-radius:10px; border:1px solid #cbd5e1; text-align:center;">
              <div style="font-size:12px; color:#475569; text-transform:uppercase; font-weight:700;">🕸️ Graph Coverage</div>
              <div style="font-size:28px; font-weight:800; color:#0284c7; margin:6px 0;">{node_count}N / {edge_count}E</div>
              <div style="font-size:11px; color:#334155;">{contra_count} contraindications | {inter_count} interactions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        safety_txt = ("🚨 Hazard" if detected_risk else "✅ Safe") if has_entered_med else "ℹ️ No Test Drug"
        safety_col = "#dc2626" if (has_entered_med and detected_risk) else ("#0d9488" if has_entered_med else "#475569")
        alt_sub = f"Alt: {best_alt}" if (has_entered_med and detected_risk) else "Current medication check"
        st.markdown(
            f"""
            <div style="background:#ffffff; padding:16px; border-radius:10px; border:1px solid #cbd5e1; text-align:center;">
              <div style="font-size:12px; color:#475569; text-transform:uppercase; font-weight:700;">🛡️ Safety Verdict</div>
              <div style="font-size:24px; font-weight:800; color:{safety_col}; margin:8px 0;">{safety_txt}</div>
              <div style="font-size:11px; color:#334155;">{alt_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
