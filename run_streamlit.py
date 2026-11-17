import subprocess
import sys
import os

if __name__ == "__main__":
    print("Launching Healthcare Graph RAG Streamlit App on http://localhost:8501 ...")
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend/app.py",
        "--server.port=8501",
        "--server.headless=true"
    ]
    subprocess.run(cmd)
