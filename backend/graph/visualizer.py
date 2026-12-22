import json
import re
from typing import Dict, Any

# Canonical Graph Entity Legend Configuration
LEGEND_CONFIG = {
    "Patient": {"color": "#8e44ad", "shape": "circle", "size": 30},
    "ExistingDisease": {"color": "#e67e22", "shape": "box", "size": 22},
    "CurrentMedication": {"color": "#2980b9", "shape": "box", "size": 22},
    "Symptom": {"color": "#f39c12", "shape": "ellipse", "size": 20},
    "InferredDisease": {"color": "#d35400", "shape": "diamond", "size": 28},
    "RecommendedMedication": {"color": "#27ae60", "shape": "box", "size": 24},
    "BlockedMedication": {"color": "#c0392b", "shape": "box", "size": 22},
    "UserChoiceRisk": {"color": "#e74c3c", "shape": "box", "size": 26},
    "UserChoiceSafe": {"color": "#27ae60", "shape": "box", "size": 26},
    "SuggestedAlternative": {"color": "#2ecc71", "shape": "box", "size": 26},
    "LifestyleGuidance": {"color": "#16a085", "shape": "box", "size": 24},
    "AvoidFactor": {"color": "#c0392b", "shape": "box", "size": 22},
}

# Regex transformations to remove any model names from nodes and edges
MODEL_SCRUB_PATTERNS = [
    (r'(?i)\b(gemini|openai|deepseek)[\-_ ]*(recommended\s*)?safe\s*alternative\s*:?', '🌟 Best Alternative: '),
    (r'(?i)[🌟✅]*\s*(gemini|openai|deepseek)[\-_ ]*recommended\s*:?', '✅ Prescribed: '),
    (r'(?i)\[\s*(gemini|openai|deepseek|model)\s*(evidence|confidence|posterior)?\s*:?\s*(\d+%?)\]', r'[Match: \3]'),
    (r'(?i)\bgoogle\s*gemini\s*(2\.5\s*flash)?\b', ''),
    (r'(?i)\bgemini\s*(2\.5\s*flash)?\b', ''),
    (r'(?i)\bopenai\s*(gpt-4o-mini|gpt-4o|gpt-4)?\b', ''),
    (r'(?i)\bgpt-4o-mini\b', ''),
    (r'(?i)\bgpt-4o\b', ''),
    (r'(?i)\bgpt-4\b', ''),
    (r'(?i)\bgpt\b', ''),
    (r'(?i)\bdeepseek-r1\b', ''),
    (r'(?i)\bdeepseek\b', ''),
    (r'(?i)\bbiomistral\b', ''),
    (r'(?i)\bbiogpt\b', ''),
]

def scrub_model_names(text: str) -> str:
    """Removes any model or vendor names (OpenAI, Gemini, DeepSeek, BioGPT, etc.) from a string."""
    if not text:
        return ""
    t = str(text)
    for pat, rep in MODEL_SCRUB_PATTERNS:
        t = re.sub(pat, rep, t)
    # Clean up empty brackets, double spaces, leading colons/hyphens
    t = re.sub(r'\[\s*\]', '', t)
    t = re.sub(r'^[ \-:]+', '', t)
    t = re.sub(r'[ \-:]+\n', '\n', t)
    t = re.sub(r'  +', ' ', t)
    return t.strip()

def normalize_and_sanitize_graph(graph_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Post-processes knowledge graph data to ensure:
    1. Every node's color and shape strictly adhere to the Graph Entity Legend.
    2. Zero model names appear inside any node's label, title, or edge description.
    3. Prevents label/edge overlap with standardized dimensions.
    """
    raw_nodes = graph_data.get("nodes", [])
    raw_edges = graph_data.get("edges", [])

    clean_nodes = []
    seen_ids = set()

    for n in raw_nodes:
        node = dict(n)
        nid = scrub_model_names(str(node.get("id") or ""))
        if not nid or nid in seen_ids:
            continue
        seen_ids.add(nid)

        grp = str(node.get("group") or "")
        lbl = str(node.get("label") or nid)
        title = str(node.get("title") or lbl)

        cleaned_lbl = scrub_model_names(lbl)
        cleaned_title = scrub_model_names(title)

        # Classify node into canonical legend group
        low_grp = grp.lower()
        low_lbl = lbl.lower()
        low_id = nid.lower()

        if any(k in low_grp or k in low_lbl or k in low_id for k in ["patient", "user profile"]):
            norm_grp = "Patient"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["existing", "pre-existing", "chronic"]):
            norm_grp = "ExistingDisease"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["currentmed", "current medication", "active med", "active therapy"]):
            norm_grp = "CurrentMedication"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["symptom"]):
            norm_grp = "Symptom"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["inferred", "candidate", "diagnosis", "etiology"]):
            norm_grp = "InferredDisease"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["userchoice", "your choice"]) and any(r in low_grp or r in low_lbl for r in ["risk", "hazard", "blocked"]):
            norm_grp = "UserChoiceRisk"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["userchoice", "your choice"]) and any(s in low_grp or s in low_lbl for s in ["safe", "verified", "cleared"]):
            norm_grp = "UserChoiceSafe"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["alternative", "substitute"]):
            norm_grp = "SuggestedAlternative"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["lifestyle", "diet", "exercise"]):
            norm_grp = "LifestyleGuidance"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["avoidfactor", "avoid"]):
            norm_grp = "AvoidFactor"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["blocked", "contraindicated", "interacting"]):
            norm_grp = "BlockedMedication"
        elif any(k in low_grp or k in low_lbl or k in low_id for k in ["recommended", "prescribed", "safe med"]):
            norm_grp = "RecommendedMedication"
        elif "disease" in low_grp:
            norm_grp = "ExistingDisease"
        elif "medication" in low_grp:
            norm_grp = "CurrentMedication"
        else:
            norm_grp = "RecommendedMedication"

        cfg = LEGEND_CONFIG.get(norm_grp, LEGEND_CONFIG["RecommendedMedication"])
        node["id"] = nid
        node["group"] = norm_grp
        node["color"] = cfg["color"]
        node["shape"] = cfg["shape"]
        node["size"] = cfg["size"]
        node["label"] = cleaned_lbl
        node["title"] = cleaned_title
        clean_nodes.append(node)

    clean_edges = []
    for e in raw_edges:
        edge = dict(e)
        src = scrub_model_names(str(edge.get("from") or ""))
        dst = scrub_model_names(str(edge.get("to") or ""))
        elbl = scrub_model_names(str(edge.get("label") or ""))
        etitle = scrub_model_names(str(edge.get("title") or ""))

        edge["from"] = src
        edge["to"] = dst
        edge["label"] = elbl
        if etitle:
            edge["title"] = etitle
        clean_edges.append(edge)

    return {
        "nodes": clean_nodes,
        "edges": clean_edges,
        "summary": graph_data.get("summary", {})
    }

def generate_interactive_graph_html(graph_data: Dict[str, Any], height: str = "600px", title: str = "Healthcare Graph RAG Clinical Reasoning") -> str:
    """
    Renders the patient-centric knowledge graph into a clean, structured,
    anti-overlap Vis.js network visualizer strictly aligned with the Graph Entity Legend.
    Guarantees all node colors match the legend and removes any model names.
    """
    sanitized = normalize_and_sanitize_graph(graph_data)
    nodes = sanitized.get("nodes", [])
    edges = sanitized.get("edges", [])

    nodes_json = json.dumps(nodes)
    edges_json = json.dumps(edges)

    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{title}</title>
  <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    body {{
      margin: 0;
      padding: 0;
      background: #f8fafc;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #0f172a;
      overflow: hidden;
    }}
    #mynetwork {{
      width: 100%;
      height: {height};
      background: radial-gradient(circle at 50% 50%, #ffffff 0%, #f0fdfa 65%, #e0f2fe 100%);
      border: 1px solid #cbd5e1;
      border-radius: 12px;
    }}
    .legend-panel {{
      position: absolute;
      top: 15px;
      left: 15px;
      background: rgba(255, 255, 255, 0.94);
      backdrop-filter: blur(8px);
      padding: 12px 18px;
      border-radius: 10px;
      border: 1px solid #cbd5e1;
      color: #0f172a;
      font-size: 12px;
      z-index: 1000;
      box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
      max-width: 260px;
    }}
    .legend-title {{
      font-weight: 700;
      margin-bottom: 8px;
      font-size: 13px;
      color: #0f766e;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      margin-bottom: 5px;
    }}
    .legend-color {{
      width: 14px;
      height: 14px;
      border-radius: 3px;
      margin-right: 8px;
      display: inline-block;
      flex-shrink: 0;
    }}
    .vis-network div.vis-navigation div.vis-button {{
      background-color: #ffffff !important;
      border: 2px solid #0d9488 !important;
      border-radius: 50% !important;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.15) !important;
      opacity: 0.96 !important;
      z-index: 1001 !important;
    }}
    .vis-network div.vis-navigation div.vis-button:hover {{
      background-color: #ccfbf1 !important;
      opacity: 1 !important;
    }}
  </style>
</head>
<body>

  <div class="legend-panel">
    <div class="legend-title">Graph Entity Legend</div>
    <div class="legend-item"><span class="legend-color" style="background:#8e44ad;"></span> Patient</div>
    <div class="legend-item"><span class="legend-color" style="background:#e67e22;"></span> Pre-Existing Disease</div>
    <div class="legend-item"><span class="legend-color" style="background:#2980b9;"></span> Current Medication (Dose & Time)</div>
    <div class="legend-item"><span class="legend-color" style="background:#f39c12;"></span> New Symptom Reported</div>
    <div class="legend-item"><span class="legend-color" style="background:#d35400;"></span> Inferred Disease Match</div>
    <div class="legend-item"><span class="legend-color" style="background:#27ae60;"></span> Results Safe</div>
    <div class="legend-item"><span class="legend-color" style="background:#c0392b;"></span> Blocked / Contraindicated</div>
    <div class="legend-item"><span class="legend-color" style="background:#e74c3c;"></span> 🚨 Your Choice (Risk Detected)</div>
    <div class="legend-item"><span class="legend-color" style="background:#2ecc71;"></span> 🌟 Suggested Best Alternative</div>
    <div class="legend-item"><span class="legend-color" style="background:#16a085;"></span> 🥗 Diet & Exercise Plan</div>
  </div>

  <div id="mynetwork"></div>

  <script type="text/javascript">
    const rawNodes = {nodes_json};
    const rawEdges = {edges_json};

    const container = document.getElementById('mynetwork');
    const data = {{
      nodes: new vis.DataSet(rawNodes),
      edges: new vis.DataSet(rawEdges)
    }};

    const options = {{
      nodes: {{
        shape: 'box',
        margin: 12,
        widthConstraint: {{
          minimum: 110,
          maximum: 180
        }},
        font: {{
          color: '#ffffff',
          size: 13,
          face: 'system-ui, -apple-system, sans-serif',
          multi: true
        }},
        borderWidth: 2,
        shadow: {{
          enabled: true,
          color: 'rgba(0,0,0,0.4)',
          size: 6,
          x: 2,
          y: 2
        }}
      }},
      edges: {{
        font: {{
          color: '#0f172a',
          size: 11,
          face: 'system-ui, -apple-system, sans-serif',
          align: 'middle',
          background: 'rgba(255, 255, 255, 0.92)',
          strokeWidth: 0
        }},
        smooth: {{
          enabled: true,
          type: 'curvedCW',
          roundness: 0.2
        }},
        arrows: {{
          to: {{
            enabled: true,
            scaleFactor: 0.85
          }}
        }}
      }},
      physics: {{
        enabled: true,
        solver: 'barnesHut',
        barnesHut: {{
          gravitationalConstant: -14000,
          centralGravity: 0.22,
          springLength: 220,
          springConstant: 0.04,
          damping: 0.16,
          avoidOverlap: 1.0
        }},
        stabilization: {{
          enabled: true,
          iterations: 300,
          updateInterval: 30
        }}
      }},
      interaction: {{
        hover: true,
        tooltipDelay: 80,
        navigationButtons: true,
        keyboard: true,
        multiselect: false
      }}
    }};

    const network = new vis.Network(container, data, options);
  </script>
</body>
</html>
"""
    return html_template
