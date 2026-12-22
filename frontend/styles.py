from urllib.parse import quote


def _build_medical_watermark_svg(stroke_color: str = "#115e59") -> str:
    """Builds an inline SVG data URI containing tiled medical & neural-graph symbols."""
    svg = f"""<svg xmlns='http://www.w3.org/2000/svg' width='360' height='360' viewBox='0 0 360 360' fill='none' stroke='{stroke_color}' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'>
  <!-- Flowing Background Waves & Curves -->
  <path d='M0 70 Q 90 40, 180 70 T 360 70' stroke-opacity='0.55'/>
  <path d='M0 245 Q 90 275, 180 245 T 360 245' stroke-opacity='0.55'/>
  <path d='M60 0 C 90 90, 30 180, 60 270 S 30 330, 60 360' stroke-opacity='0.35'/>

  <!-- Stethoscope (top-left) -->
  <path d='M28 22 v16 a14 14 0 0 0 28 0 V22'/>
  <circle cx='28' cy='20' r='2.5'/>
  <circle cx='56' cy='20' r='2.5'/>
  <path d='M42 52 v14 a12 12 0 0 0 24 0 v-10'/>
  <circle cx='66' cy='52' r='6'/>

  <!-- Medical Cross & Rx Medicine Symbol (top-center) -->
  <path d='M132 22 h10 v10 h10 v10 h-10 v10 h-10 v-10 h-10 v-10 h10 z'/>
  <text x='168' y='48' font-family='serif' font-size='20' font-weight='bold' fill='{stroke_color}' stroke='none'>Rx</text>

  <!-- ECG Heartbeat Wave (top-right) -->
  <polyline points='230,42 252,42 260,22 268,60 278,30 286,42 325,42'/>

  <!-- Magnifying Glass (mid-left) -->
  <circle cx='44' cy='135' r='16'/>
  <line x1='56' y1='147' x2='70' y2='161' stroke-width='2.6'/>
  <path d='M38 135 h12 M44 129 v12' stroke-width='1.5'/>

  <!-- Neural Network / Knowledge Graph Nodes (center) -->
  <circle cx='145' cy='125' r='5'/>
  <circle cx='185' cy='110' r='5'/>
  <circle cx='185' cy='145' r='5'/>
  <circle cx='222' cy='128' r='6'/>
  <line x1='150' y1='123' x2='180' y2='112'/>
  <line x1='150' y1='127' x2='180' y2='143'/>
  <line x1='190' y1='112' x2='216' y2='125'/>
  <line x1='190' y1='143' x2='216' y2='131'/>
  <line x1='185' y1='115' x2='185' y2='140'/>

  <!-- BP Machine / Sphygmomanometer (mid-right) -->
  <rect x='275' y='108' width='32' height='22' rx='3'/>
  <line x1='282' y1='114' x2='300' y2='114'/>
  <line x1='282' y1='122' x2='296' y2='122'/>
  <circle cx='325' cy='118' r='12'/>
  <line x1='325' y1='118' x2='332' y2='111'/>
  <path d='M291 130 v14 h34 v-14'/>
  <ellipse cx='325' cy='154' rx='6' ry='9'/>

  <!-- Capsules & Tablets (bottom-left) -->
  <g transform='translate(28,215) rotate(-30)'>
    <rect x='0' y='0' width='36' height='16' rx='8'/>
    <line x1='18' y1='0' x2='18' y2='16'/>
  </g>
  <circle cx='92' cy='218' r='10'/>
  <line x1='85' y1='218' x2='99' y2='218'/>

  <!-- DNA Helix (bottom-center) -->
  <path d='M165 190 c18 12, -18 28, 0 40 c18 12, -18 28, 0 40'/>
  <path d='M183 190 c-18 12, 18 28, 0 40 c-18 12, 18 28, 0 40'/>
  <line x1='168' y1='200' x2='180' y2='200'/>
  <line x1='168' y1='220' x2='180' y2='220'/>
  <line x1='168' y1='240' x2='180' y2='240'/>
  <line x1='168' y1='260' x2='180' y2='260'/>

  <!-- Heart & Pulse (bottom-right) -->
  <path d='M292 225 c-14-10-22-19-22-29 0-7 5-12 12-12 4 0 8 2 10 6 2-4 6-6 10-6 7 0 12 5 12 12 0 10-8 19-22 29z'/>
  <polyline points='276,202 286,202 290,194 294,210 298,202 308,202'/>

  <!-- Syringe & Thermometer (lower row) -->
  <g transform='translate(38,295) rotate(-45)'>
    <rect x='0' y='0' width='28' height='10' rx='2'/>
    <line x1='28' y1='5' x2='40' y2='5'/>
    <line x1='-8' y1='5' x2='0' y2='5'/>
    <line x1='-8' y1='1' x2='-8' y2='9'/>
  </g>
  <rect x='135' y='292' width='10' height='36' rx='5'/>
  <circle cx='140' cy='332' r='8'/>
  <line x1='140' y1='304' x2='140' y2='326'/>

  <!-- Secondary Neural Cluster (bottom-right corner) -->
  <circle cx='255' cy='310' r='4'/>
  <circle cx='290' cy='295' r='4'/>
  <circle cx='318' cy='322' r='5'/>
  <line x1='259' y1='308' x2='286' y2='297'/>
  <line x1='294' y1='298' x2='314' y2='319'/>
  <line x1='259' y1='311' x2='313' y2='322'/>
</svg>"""
    return f"data:image/svg+xml,{quote(svg)}"


def get_custom_css() -> str:
    watermark_uri = _build_medical_watermark_svg("#115e59")

    return f"""
    <style>
      /* Light Clinical Healthcare Portal Theme */
      .stApp, .main {{
        background: linear-gradient(135deg, #f8fafc 0%, #f0fdfa 50%, #e0f2fe 100%) !important;
        color: #0f172a !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      }}

      /* Tiled Medical-Icon Watermark */
      .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;
        pointer-events: none;
        z-index: 0;
        opacity: 0.11;
        background-repeat: repeat;
        background-size: 360px 360px;
        background-image: url("{watermark_uri}");
      }}

      [data-testid="stAppViewContainer"] > .main {{
        position: relative;
        z-index: 1;
      }}

      /* Header bar */
      header[data-testid="stHeader"] {{
        background: rgba(248, 250, 252, 0.85) !important;
        backdrop-filter: blur(8px);
      }}

      /* Sidebar */
      [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #ffffff 0%, #f0fdfa 100%) !important;
        border-right: 1px solid #cbd5e1 !important;
        color: #0f172a !important;
      }}
      [data-testid="stSidebar"] * {{
        color: #0f172a;
      }}

      /* Typography */
      h1, h2, h3, h4 {{
        color: #0f766e !important;
        font-weight: 700 !important;
        letter-spacing: -0.01em;
      }}
      p, li, label, .stMarkdown {{
        color: #0f172a !important;
      }}
      [data-testid="stCaptionContainer"],
      [data-testid="stCaptionContainer"] p,
      .stCaption,
      small {{
        color: #1e293b !important;
        opacity: 1 !important;
        font-weight: 500 !important;
      }}

      /* Top Healthcare Banner */
      .healthcare-banner {{
        background: linear-gradient(135deg, #ffffff 0%, #f0fdfa 65%, #e0f2fe 100%);
        border: 1px solid #99f6e4;
        border-left: 5px solid #0d9488;
        border-radius: 14px;
        padding: 18px 24px;
        margin-bottom: 18px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06);
      }}
      .healthcare-banner-title {{
        font-size: 22px;
        font-weight: 800;
        color: #0f172a;
        margin: 0;
      }}
      .healthcare-banner-sub {{
        font-size: 13px;
        color: #0f766e;
        margin-top: 4px;
      }}
      .healthcare-status-pill {{
        background: rgba(13, 148, 136, 0.12);
        border: 1px solid #0d9488;
        color: #0f766e;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        white-space: nowrap;
      }}

      /* Text Bars, Inputs, Selectboxes & TextAreas (Solid Opaque White, No Watermark Bleed) */
      [data-baseweb="input"],
      [data-baseweb="input"] > div,
      [data-baseweb="base-input"],
      [data-baseweb="base-input"] > div,
      [data-baseweb="textarea"],
      [data-baseweb="textarea"] > div,
      [data-baseweb="select"],
      [data-baseweb="select"] > div,
      [data-testid="stNumberInput"] div[data-baseweb="input"],
      [data-testid="stTextInput"] div[data-baseweb="input"],
      [data-testid="stTextArea"] div[data-baseweb="textarea"] {{
        background-color: #ffffff !important;
        border: 1.5px solid #94a3b8 !important;
        border-radius: 8px !important;
        color: #0f172a !important;
        opacity: 1 !important;
      }}
      [data-baseweb="input"]:focus-within,
      [data-baseweb="textarea"]:focus-within,
      [data-baseweb="select"] > div:focus-within {{
        border-color: #0d9488 !important;
        box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.22) !important;
      }}
      input, textarea {{
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
        caret-color: #0d9488 !important;
      }}
      input::placeholder, textarea::placeholder {{
        color: #64748b !important;
        -webkit-text-fill-color: #64748b !important;
        opacity: 1 !important;
      }}
      [data-baseweb="select"] span,
      [data-baseweb="select"] div,
      [data-baseweb="select"] input {{
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
      }}
      [data-baseweb="select"] svg {{
        color: #0f766e !important;
        fill: #0f766e !important;
      }}
      [data-baseweb="tag"] {{
        background-color: #ccfbf1 !important;
        border: 1px solid #5eead4 !important;
        color: #0f766e !important;
      }}
      [data-baseweb="tag"] span {{
        color: #0f766e !important;
        -webkit-text-fill-color: #0f766e !important;
      }}
      [data-baseweb="popover"],
      [data-baseweb="popover"] > div,
      [role="listbox"],
      [role="option"] {{
        background-color: #ffffff !important;
        color: #0f172a !important;
      }}
      [role="option"]:hover {{
        background-color: #f0fdfa !important;
      }}

      /* Solid Opaque Boxes ONLY for Forms, Expanders, Dialogs & Dataframes (Keep tab panels transparent so watermark shows behind outside text) */
      [data-testid="stForm"],
      [data-testid="stExpander"],
      [data-testid="stExpander"] > details,
      [data-testid="stExpander"] summary,
      [data-testid="stDataFrame"],
      [data-testid="stDialog"] [role="dialog"] {{
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px !important;
        color: #0f172a !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
        position: relative;
        z-index: 2;
      }}
      [data-testid="stTabs"] [role="tabpanel"] {{
        background: transparent !important;
        padding-top: 12px !important;
      }}
      [data-testid="stExpander"] summary {{
        border: none !important;
      }}
      [data-testid="stAlert"] {{
        background-color: #f0f9ff !important;
        border: 1px solid #bae6fd !important;
        color: #0f172a !important;
        position: relative;
        z-index: 2;
      }}
      [data-testid="stAlert"] * {{
        color: #0f172a !important;
      }}
      [data-testid="stRadio"] label,
      [data-testid="stCheckbox"] label,
      [data-testid="stWidgetLabel"] label,
      [data-testid="stWidgetLabel"] p {{
        color: #0f172a !important;
        font-weight: 600 !important;
      }}
      [data-testid="stFileUploaderDropzone"] {{
        background-color: #ffffff !important;
        border: 1.5px dashed #0d9488 !important;
        border-radius: 10px !important;
        color: #0f172a !important;
      }}

      /* Metric & Stat Cards */
      .stat-card, [data-testid="stMetric"] {{
        background: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
      }}
      [data-testid="stMetricLabel"] {{
        color: #475569 !important;
      }}
      [data-testid="stMetricValue"] {{
        color: #0f766e !important;
      }}
      .stat-card .title {{
        font-size: 13px;
        text-transform: uppercase;
        color: #475569;
        font-weight: 600;
        letter-spacing: 0.5px;
      }}
      .stat-card .value {{
        font-size: 24px;
        font-weight: 700;
        color: #0f766e;
        margin-top: 4px;
      }}

      /* Adapt any inline dark cards to light clinical surface */
      [data-testid="stMarkdownContainer"] div[style*="background:#1e293b"] {{
        background: #ffffff !important;
        border-color: #cbd5e1 !important;
        color: #0f172a !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
      }}
      [data-testid="stMarkdownContainer"] div[style*="color:#cbd5e1"] {{
        color: #334155 !important;
      }}
      [data-testid="stMarkdownContainer"] div[style*="color:#94a3b8"] {{
        color: #475569 !important;
      }}
      [data-testid="stMarkdownContainer"] div[style*="color:#38bdf8"],
      [data-testid="stMarkdownContainer"] span[style*="color:#38bdf8"] {{
        color: #0f766e !important;
      }}

      /* Tabs styling (Smooth Curved Corners & White Active Text) */
      .stTabs [data-baseweb="tab-list"] {{
        gap: 8px;
        background-color: #e2e8f0 !important;
        padding: 6px !important;
        border-radius: 14px !important;
        border: 1px solid #cbd5e1 !important;
      }}
      .stTabs [data-baseweb="tab-highlight"] {{
        display: none !important;
      }}
      .stTabs [data-baseweb="tab"] {{
        border-radius: 10px !important;
        padding: 8px 18px !important;
        color: #334155 !important;
        font-weight: 600 !important;
        overflow: hidden !important;
      }}
      .stTabs [data-baseweb="tab"][aria-selected="true"] {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border-radius: 10px !important;
      }}
      .stTabs [data-baseweb="tab"][aria-selected="true"] *,
      .stTabs [data-baseweb="tab"][aria-selected="true"] p {{
        color: #ffffff !important;
      }}

      /* Alert & Warning Cards */
      .warning-card {{
        background: #fef2f2;
        border: 1px solid #ef4444;
        border-left: 5px solid #ef4444;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #991b1b;
      }}
      .safe-card {{
        background: #f0fdfa;
        border: 1px solid #14b8a6;
        border-left: 5px solid #0d9488;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #115e59;
      }}
      .info-card {{
        background: #f0f9ff;
        border: 1px solid #0ea5e9;
        border-left: 5px solid #0284c7;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #075985;
      }}

      /* Time & Dosage badges */
      .time-badge {{
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #7dd3fc;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        font-weight: 600;
        margin-left: 6px;
      }}
      .dose-badge {{
        display: inline-block;
        background: #ccfbf1;
        color: #0f766e;
        border: 1px solid #5eead4;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        font-weight: 600;
        margin-left: 6px;
      }}

      /* Buttons */
      .stButton>button,
      [data-testid="stFormSubmitButton"]>button {{
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%) !important;
        color: #ffffff !important;
        border-radius: 10px !important;
        border: none !important;
        padding: 8px 18px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
      }}
      .stButton>button *,
      [data-testid="stFormSubmitButton"]>button * {{
        color: #ffffff !important;
      }}
      .stButton>button:hover,
      [data-testid="stFormSubmitButton"]>button:hover {{
        background: linear-gradient(135deg, #0f766e 0%, #0369a1 100%) !important;
        box-shadow: 0 4px 14px rgba(13, 148, 136, 0.28) !important;
      }}
    </style>
    """
