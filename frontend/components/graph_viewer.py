import streamlit as st
import streamlit.components.v1 as components
from typing import Dict, Any

def render_graph_view(graph_html: str, graph_data: Dict[str, Any]):
    """
    Renders the interactive Graph RAG visualization in Streamlit.
    """
    summary = graph_data.get("summary", {})
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

    st.markdown("### 🕸️ Knowledge Graph Traversal & Clinical Relationship Network")
    st.markdown(
        "Below is the **patient-centric knowledge graph** dynamically synthesized by Graph RAG. "
        "It connects your existing disease history and active medication schedule with new symptoms, "
        "evaluating candidate therapies and explicitly flagging dangerous contraindications in **red**."
    )

    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Graph Nodes", len(nodes))
    with col2:
        st.metric("Connected Edges", len(edges))
    with col3:
        st.metric("Safe Recommended Meds", summary.get("safe_medications_count", 0))
    with col4:
        st.metric("Flagged Risks / Blocked", summary.get("contraindications_count", 0) + summary.get("drug_interactions_count", 0))

    # Render HTML iframe
    components.html(graph_html, height=620, scrolling=False)

    # Node Details Expander
    with st.expander("🔍 Inspect Knowledge Graph Entities & Relations"):
        st.markdown("**Graph Entity Nodes:**")
        node_display = [
            {
                "Entity ID": str(n.get("id") or ""),
                "Type / Category": str(n.get("group") or ""),
                "Display Label": str(n.get("label") or "").replace("\n", " "),
                "Clinical Notes": str(n.get("title") or "").replace("<br>", " | ")
            }
            for n in nodes
        ]
        st.dataframe(node_display, use_container_width=True)

        st.markdown("**Graph Relational Edges:**")
        edge_display = [
            {
                "Source Node": e.get("from"),
                "Target Node": e.get("to"),
                "Relationship": e.get("label"),
                "Warning / Alert": "⚠️ CRITICAL ALERT" if e.get("dashes") else "Standard Clinical Path"
            }
            for e in edges
        ]
        st.dataframe(edge_display, use_container_width=True)
