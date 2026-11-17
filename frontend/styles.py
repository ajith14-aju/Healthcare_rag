def get_custom_css() -> str:
    return """
    <style>
      /* Main container aesthetics */
      .main {
        background-color: #0b1120;
        color: #f1f5f9;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      }
      
      /* Headers */
      h1, h2, h3, h4 {
        color: #38bdf8 !important;
        font-weight: 700 !important;
      }
      
      /* Metric / Stat Card */
      .stat-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
      }
      .stat-card .title {
        font-size: 13px;
        text-transform: uppercase;
        color: #94a3b8;
        font-weight: 600;
        letter-spacing: 0.5px;
      }
      .stat-card .value {
        font-size: 24px;
        font-weight: 700;
        color: #38bdf8;
        margin-top: 4px;
      }
      
      /* Alert & Warning Cards */
      .warning-card {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid #ef4444;
        border-left: 5px solid #ef4444;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #fca5a5;
      }
      .safe-card {
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid #22c55e;
        border-left: 5px solid #22c55e;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #86efac;
      }
      .info-card {
        background: rgba(14, 165, 233, 0.12);
        border: 1px solid #0ea5e9;
        border-left: 5px solid #0ea5e9;
        border-radius: 8px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #bae6fd;
      }

      /* Time badge styling */
      .time-badge {
        display: inline-block;
        background: #1e3a8a;
        color: #93c5fd;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        font-weight: 600;
        margin-left: 6px;
      }
      .dose-badge {
        display: inline-block;
        background: #064e3b;
        color: #6ee7b7;
        border-radius: 6px;
        padding: 3px 8px;
        font-size: 12px;
        font-weight: 600;
        margin-left: 6px;
      }
      
      /* Streamlit elements cleanup */
      .stButton>button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.2s ease;
      }
      .stButton>button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #075985 100%);
        box-shadow: 0 4px 12px rgba(2, 132, 199, 0.35);
      }
    </style>
    """
