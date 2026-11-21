import json
from typing import Dict, Any

def generate_interactive_graph_html(graph_data: Dict[str, Any], height: str = "600px", title: str = "Healthcare Graph RAG Clinical Reasoning") -> str:
    """
    Renders the patient-centric knowledge graph into a clean, structured,
    anti-overlap Vis.js network visualizer strictly aligned with the Graph Entity Legend.
    """
    nodes = graph_data.get("nodes", [])
    edges = graph_data.get("edges", [])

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
      background: #0f172a;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #e2e8f0;
      overflow: hidden;
    }}
    #mynetwork {{
      width: 100%;
      height: {height};
      background: radial-gradient(circle at 50% 50%, #1e293b 0%, #0f172a 100%);
      border: 1px solid #334155;
      border-radius: 12px;
    }}
    .legend-panel {{
      position: absolute;
      top: 15px;
      left: 15px;
      background: rgba(15, 23, 42, 0.92);
      backdrop-filter: blur(8px);
      padding: 12px 18px;
      border-radius: 10px;
      border: 1px solid #334155;
      font-size: 12px;
      z-index: 1000;
      box-shadow: 0 4px 14px rgba(0,0,0,0.45);
      max-width: 260px;
    }}
    .legend-title {{
      font-weight: 700;
      margin-bottom: 8px;
      font-size: 13px;
      color: #38bdf8;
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
    .info-tooltip {{
      position: absolute;
      bottom: 15px;
      right: 15px;
      background: rgba(15, 23, 42, 0.92);
      border: 1px solid #0284c7;
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 12px;
      max-width: 320px;
      color: #94a3b8;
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
    <div class="legend-item"><span class="legend-color" style="background:#27ae60;"></span> Safe Recommended Medication</div>
    <div class="legend-item"><span class="legend-color" style="background:#c0392b;"></span> Blocked / Contraindicated</div>
    <div class="legend-item"><span class="legend-color" style="background:#e74c3c;"></span> 🚨 Your Choice (Risk Detected)</div>
    <div class="legend-item"><span class="legend-color" style="background:#2ecc71;"></span> 🌟 Suggested Best Alternative</div>
  </div>

  <div class="info-tooltip">
    <strong style="color:#f8fafc;">💡 Interactive Navigation:</strong><br>
    • Drag to pan | Scroll to zoom in/out<br>
    • Hover over nodes/edges for clinical details<br>
    • Drag any node to reposition freely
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
          color: '#e2e8f0',
          size: 11,
          face: 'system-ui, -apple-system, sans-serif',
          align: 'middle',
          background: 'rgba(15, 23, 42, 0.88)',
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
