from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.config import settings
from backend.database.session import init_db
from backend.routers import auth_router, patient_router, rag_router

# Initialize FastAPI App
app = FastAPI(
    title=settings.APP_NAME,
    description="Knowledge Graph Retrieval-Augmented Generation for Healthcare with Contraindication Cross-Examination & Dosage Timing Scheduling",
    version="1.0.0"
)

# Enable CORS for frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Startup event to ensure database is created
@app.on_event("startup")
def on_startup():
    init_db()

# Mount API Routers
app.include_router(auth_router.router, prefix=settings.API_PREFIX)
app.include_router(patient_router.router, prefix=settings.API_PREFIX)
app.include_router(rag_router.router, prefix=settings.API_PREFIX)

@app.get("/")
def root():
    return {
        "app": settings.APP_NAME,
        "status": "online",
        "documentation": "/docs",
        "neo4j_integration": "active" if settings.NEO4J_ENABLED else "hybrid_networkx"
    }

@app.get("/api/health")
def health_check():
    return {"status": "healthy"}
