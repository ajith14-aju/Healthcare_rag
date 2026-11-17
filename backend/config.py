import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Load .env file if present
load_dotenv(BASE_DIR / ".env")

class Settings:
    # App
    APP_NAME: str = "Healthcare Graph RAG"
    API_PREFIX: str = "/api"
    DEBUG: bool = True
    SECRET_KEY: str = os.getenv("SECRET_KEY", "healthcare-graph-rag-super-secret-key-2026")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24  # 1 day

    # Relational Database (Stack Requirement 3: PostgreSQL / with SQLite zero-config fallback)
    # E.g. "postgresql://user:password@localhost:5432/healthcare_db"
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{BASE_DIR / 'data' / 'healthcare.db'}"
    )

    # Graph Database (Stack Requirement 5: Neo4j)
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")
    NEO4J_ENABLED: bool = os.getenv("NEO4J_ENABLED", "false").lower() in ("true", "1")

    # LLM API (Stack Requirement 2: OpenAI API & Gemini API)
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

    # Paths
    DATA_DIR: Path = BASE_DIR / "data"
    KNOWLEDGE_JSON: Path = DATA_DIR / "medical_knowledge.json"
    CORPUS_TXT: Path = DATA_DIR / "medical_corpus.txt"

settings = Settings()
