# 🏥 Healthcare Graph RAG: Connected Clinical Decision-Support System

An end-to-end Healthcare Knowledge Graph Retrieval-Augmented Generation (Graph RAG) system that connects symptoms, pre-existing diseases, active medications, risk factors, and contraindications to deliver safe, explainable, and multi-hop clinical decision support.

---

## 🎯 Problem Statement & Why Graph RAG?
Healthcare information is fundamentally interconnected:
- Traditional **vector-only retrieval** matches keywords or semantic text similarity. However, it fails to understand explicit relational dependencies.
- **The Danger of Vector-Only Retrieval:** A patient with **Hypertension** taking **Lisinopril** reports new acute **Joint Pain**. Vector search might retrieve *Ibuprofen* as a top-ranked treatment for joint pain without realizing the severe drug-drug interaction (NSAIDs blunt ACE-inhibitor efficacy and spike acute kidney failure risk) or drug-disease contraindications.
- **The Graph RAG Solution:** By modeling medical knowledge as a structured Knowledge Graph, the system traverses connections:
  $$\text{Symptom} \xrightarrow{\text{indicates}} \text{Disease} \xrightarrow{\text{treated by}} \text{Candidate Medication}$$
  $$\text{Candidate Medication} \xrightarrow{\text{CONTRAINDICATED IN}} \text{Patient's Pre-existing Condition}$$
  $$\text{Candidate Medication} \xrightarrow{\text{INTERACTS WITH}} \text{Patient's Current Medication}$$
  The AI model judges the patient's condition **in the form of a graph**, screening out dangerous medications and recommending verified safe alternatives with exact **dosages** and **administration timings (`Morning`, `Noon`, `Night`)**.

---

## 🛠️ Tools & Technologies Stack

| Requirement | Technology | Implementation in this Project |
| :--- | :--- | :--- |
| **1. Language & Git** | Python, Git | Python 3.15, Git version controlled |
| **2. Frameworks & APIs** | FastAPI, Streamlit, OpenAI API | FastAPI REST API (`/api/auth`, `/api/patient`, `/api/rag`), Streamlit interactive UI, OpenAI / Gemini / Clinical Engine |
| **3. Relational DB** | PostgreSQL | SQLAlchemy ORM supporting PostgreSQL & zero-config SQLite fallback |
| **4. Vector DB** | Semantic Vector Store | Semantic Cosine & TF-IDF Vector Store indexing medical monographs |
| **5. Graph DB** | Neo4j & NetworkX | Official Neo4j Driver with Cypher queries + embedded hybrid graph engine |

### Hardware Requirements (Optimized for Efficiency):
- **CPU:** Intel Core i5 or AMD Ryzen 5
- **RAM:** 8 GB to 16 GB RAM
- **Storage:** 256 GB SSD
- **Graphics:** No dedicated GPU needed (runs smoothly on integrated graphics)

---

## 🔄 End-to-End Workflow & Architecture

```mermaid
flowchart TD
    subgraph Intake["1. Patient Intake & Authentication"]
        A[User Login / Registration] --> B[Pre-Existing Disease History]
        B -->|Yes| C[Active Medications, Dosages & Timing: Morning/Noon/Night]
        B -->|No| D[Confirmed No Prior Condition]
        C --> E[New Symptoms Reported]
        D --> E
    end

    subgraph GraphRAG["2. Graph RAG Traversal & Safety Cross-Examination"]
        E --> F[Match Symptoms to Candidate Diseases]
        F --> G[Retrieve Standard Medications from Graph]
        G --> H{Contraindication & Drug Interaction Check}
        H -->|Risk Detected| I[Flag Warning & Block Unsafe Meds in Red]
        H -->|Safe| J[Clear Safe Medications with Dosage & Schedule]
        E --> K[Vector DB: Retrieve Clinical Monograph Chunks]
    end

    subgraph Output["3. Graph Judgment & Visual Output"]
        I --> L[Dynamic Patient-Centric Subgraph]
        J --> L
        K --> M[AI Clinical Judgment Synthesis]
        L --> N[Interactive Vis.js Graph Rendering in UI]
        M --> O[Safe Medication Schedule with Timing Badges]
    end
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites & Virtual Environment
Ensure you have Python 3.10+ and Git installed.
Clone or navigate to the repository:
```bash
cd Healthcare_rag
```

### 2. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
- For **PostgreSQL**: Set `DATABASE_URL=postgresql://user:password@localhost:5432/healthcare_rag`
- For **Neo4j**: Set `NEO4J_ENABLED=true` and your `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`
- For **OpenAI API**: Set `OPENAI_API_KEY=sk-...` (if not set, the built-in clinical reasoning engine generates the report deterministically).

### 4. Run the Application

#### Option A: Launch the Streamlit Frontend (Interactive Dashboard)
```bash
python -m streamlit run frontend/app.py
```
Open your browser at **http://localhost:8501**.

#### Option B: Launch the FastAPI Backend (REST API Server)
```bash
python run_fastapi.py
```
Open your browser at **http://127.0.0.1:8000/docs** to test the interactive Swagger REST API.

---

## 🧑‍⚕️ Clinical Walkthrough Example

1. **Sign In**: Log in as a separate user (e.g. `Ajith Kumar`).
2. **Pre-existing Disease**: Select **Hypertension**.
3. **Current Medication**: Input **Lisinopril**, Dosage: **10 mg**, Timing: **Morning**.
4. **New Symptoms**: Select **Joint Pain** and **Knee Swelling**.
5. **Graph RAG Result**:
   - Inferred Disease: *Osteoarthritis / Acute Joint Inflammation*
   - Blocked Medication: **Ibuprofen (NSAID)** is flagged with a red dashed edge and blocked because NSAIDs blunt ACE inhibitors (Lisinopril) and induce acute kidney injury.
   - Recommended Safe Medication: **Paracetamol**, Dosage: **650 mg**, Timing: **Morning, Night (after meals)**.
   - Interactive Graph: Visualized with color-coded nodes for Patient, Diseases, Medications, Symptoms, and Warning Edges!
