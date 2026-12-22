# 🏥 Healthcare Graph RAG: LLM Model-Powered Connected Clinical System

An end-to-end Healthcare Knowledge Graph Retrieval-Augmented Generation (Graph RAG) system where a **Large Language Model (LLM)** dynamically processes medical queries, traverses clinical ontology relations, evaluates contraindications, and **generates an interactive Knowledge Graph** with safe medication dosages and administration schedules (`Morning`, `Noon`, `Night`).

---

## 🎯 What Makes This System LLM Model-Driven?
Traditional systems either use basic vector keyword matching or static rule scripts. In this project:
1. **The LLM Model is the Brain:** The LLM model ingests the patient's pre-existing conditions, active medications, dosage schedules, newly presented symptoms, and vector-retrieved medical monograph evidence.
2. **LLM-Generated Knowledge Graph:** Instead of hardcoded trees, the **LLM Model dynamically synthesizes the graph structure** (`nodes`, `edges`, risk conflict edges, and alternative therapy links) as structured JSON.
3. **Multi-Hop Safety Traversal:** The LLM identifies whether a medicine the patient intends to take (e.g. Ibuprofen) is a **RISK** given their diagnosed disease (e.g. Hypertension, Peptic Ulcers) or current drug schedule (e.g. Lisinopril). If risky, the LLM suggests the **BEST safe alternative** (e.g. Paracetamol) with prescribed dosages and optimal timing.
4. **Multi-Provider LLM Engine:**
   - **OpenAI API:** GPT-4o-mini / GPT-4o
   - **Google Gemini API:** Gemini 3.5 Flash-lite
   - **Embedded Clinical LLM Engine:** Built-in high-precision zero-key reasoning engine that guarantees the app works 100% out of the box without requiring API credits or external keys.

---

## 🛠️ Tools & Technologies Stack

| Stack Requirement | Technology | Implementation |
| :--- | :--- | :--- |
| **1. Language & Git** | Python, Git | Python 3.15, Git version controlled |
| **2. Frameworks & APIs** | FastAPI, Streamlit, OpenAI / Gemini API | FastAPI REST API backend, Streamlit interactive portal, OpenAI & Gemini LLM integrations |
| **3. Relational DB** | PostgreSQL / SQLite | SQLAlchemy ORM for patient accounts, medical histories, and consultation logs |
| **4. Vector DB** | Semantic Vector Store | Cosine & TF-IDF similarity vector retrieval over clinical pharmacology monographs |
| **5. Graph DB** | Neo4j & NetworkX | Official Neo4j Driver with Cypher queries + Vis.js physics-based interactive graph renderer |

---

## 🔄 LLM Graph RAG Architecture

```mermaid
flowchart TD
    subgraph Intake["1. Patient History & Intake"]
        A[User Login / Profile] --> B[Pre-Existing Disease History]
        B -->|Yes| C[Active Medications, Dosages & Timing: Morning/Noon/Night]
        B -->|No| D[Confirmed No Prior Condition]
        C --> E[New Symptoms Encountered]
        D --> E
        E --> F[Optional: Medicine Taken / Planned for New Symptom]
    end

    subgraph RAG_Retrieval["2. Hybrid RAG Context Retrieval"]
        E --> G[Vector DB: Retrieve Clinical Monograph Evidence]
        F --> G
        E --> H[Knowledge Graph Ontology Context]
    end

    subgraph LLM_Engine["3. LLM Model Graph Generation"]
        G --> I[LLM Model: OpenAI / Gemini / Embedded Engine]
        H --> I
        I --> J[LLM Synthesizes Clinical Knowledge Graph Nodes & Edges]
        I --> K{LLM Safety Cross-Check}
        K -->|Risk Detected| L[Generate Red Conflict Nodes & Alert Edges]
        K -->|Risk Detected| M[LLM Recommends Best Safe Alternative]
        K -->|Safe| N[Generate Approved Green Nodes & Regimen]
    end

    subgraph UI_Output["4. Interactive Visual Output"]
        J --> O[Interactive Vis.js Knowledge Graph in UI]
        L --> O
        M --> O
        N --> O
        I --> P[LLM Clinical Consultation & Prescription Report]
    end
```

---

## 🚀 Step-by-Step Guide: How to Run and Execute

### Step 1: Open Terminal & Navigate to Directory
Open PowerShell or your command line and navigate to the project directory:
```powershell
cd c:\Users\ajith\OneDrive\Documents\Healthcare_rag
```

### Step 2: Install Required Dependencies
Run:
```powershell
python -m pip install -r requirements.txt
```

### Step 3: (Optional) Configure Your LLM API Key
You can either:
- **Option 1 (Directly in Web UI):** Paste your OpenAI (`sk-...`) or Gemini (`AIza...`) key in the sidebar of the Streamlit app.
- **Option 2 (In `.env` file):** Copy `.env.example` to `.env` and set:
  ```env
  OPENAI_API_KEY=your_openai_api_key_here
  OPENAI_MODEL=gpt-4o-mini
  # OR
  GEMINI_API_KEY=your_gemini_api_key_here
  ```
- **Option 3 (Zero-Key Mode):** Leave it empty! The built-in **Embedded Clinical LLM Engine** will run all graph generation and clinical reasoning locally with 0 cost.

### Step 4: Run the Streamlit Web Application
Execute:
```powershell

python -m streamlit run frontend/app.py --server.port 8501

```
Open your web browser and go to:
👉 **http://localhost:8501**

### Step 5: (Optional) Run the FastAPI REST Server
In a second terminal window, run:
```powershell
python run_fastapi.py
```
Open your web browser to test the interactive Swagger API documentation:
👉 **http://127.0.0.1:8000/docs**

---

## 🧑‍⚕️ Step-by-Step Execution Walkthrough (In the Browser)

1. **Sign In**:
   - Open **http://localhost:8501**.
   - Click **"🚀 Fast Login as 'Patient with Hypertension'"** (or register a new patient profile).
2. **Review Step 1 & 2 (Pre-Existing Diseases & Active Medications)**:
   - Notice the patient has diagnosed **Hypertension**.
   - Notice active medication: **Lisinopril**, Dosage: **10 mg**, Administration Time: **Morning**.
3. **Input Step 3 (New Symptoms & Patient Choice)**:
   - Select symptoms: **Joint Pain** and **Knee Swelling**.
   - Under *"Medicine Taken / Planned for These New Symptoms"*, check the box.
   - Enter **Ibuprofen**, Dosage: **400 mg**, Time: **Noon**.
4. **Trigger LLM Model Graph Generation**:
   - Click the button: **"🔬 Generate LLM Knowledge Graph & Analyze Clinical Safety"**.
5. **Inspect the LLM RAG Results**:
   - **Tab 1 (🕸️ LLM-Generated Knowledge Graph Judgment):**
     - See the complete knowledge graph generated by the LLM.
     - **Ibuprofen** is rendered as a prominent **Red Node** with red dashed conflict edges pointing to **Hypertension** and **Lisinopril**.
     - A green directed edge points from Ibuprofen to **`🌟 BEST ALTERNATIVE: Paracetamol`**.
   - **Tab 2 (📋 LLM Clinical Prescriptions & Report):**
     - Top Alert: Explains that NSAIDs (Ibuprofen) blunt blood pressure control and elevate acute kidney failure risk.
     - Suggests **Paracetamol (650 mg, Morning & Night)** as the optimal, safe therapy.
     - Full narrative clinical report synthesized by the LLM model.
6. **Test Automated EHR Document Extraction (Objective 3)**:
   - Switch to the tab **`📄 Auto-Extract from Clinical Documents`**.
   - Paste any raw doctor's note or medical report and click **"⚡ Extract Entities & Relationships Automatically"**.
   - Watch the system extract diseases, symptoms, medications with dosages & schedules, and relational links automatically!
