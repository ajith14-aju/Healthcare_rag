import json
import logging
import networkx as nx
from typing import List, Dict, Any, Optional, Tuple
from backend.config import settings
from backend.graph.neo4j_client import neo4j_client

logger = logging.getLogger(__name__)

class HealthcareKnowledgeGraph:
    """Core Knowledge Graph engine for Healthcare Graph RAG."""

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.raw_data = {}
        self.load_ontology()

    def load_ontology(self):
        """Load medical ontology from JSON file and populate graph."""
        try:
            if settings.KNOWLEDGE_JSON.exists():
                with open(settings.KNOWLEDGE_JSON, "r", encoding="utf-8") as f:
                    self.raw_data = json.load(f)
                self._build_graph()
                # Also sync to Neo4j if connected
                if neo4j_client.is_connected:
                    neo4j_client.sync_ontology_to_neo4j(self.raw_data)
            else:
                logger.warning(f"Knowledge JSON file not found at {settings.KNOWLEDGE_JSON}")
        except Exception as e:
            logger.error(f"Error loading knowledge ontology: {e}")

    def _build_graph(self):
        """Construct the NetworkX medical knowledge graph."""
        self.graph.clear()

        # Add Diseases, Symptoms, Risk Factors, and Medications
        for disease in self.raw_data.get("diseases", []):
            d_name = disease["name"]
            self.graph.add_node(
                d_name,
                type="Disease",
                category=disease.get("category", "General"),
                description=disease.get("description", ""),
                color="#e74c3c",  # Red
                shape="dot",
                size=25
            )

            # Symptoms -> indicates -> Disease
            for sym in disease.get("symptoms", []):
                self.graph.add_node(
                    sym,
                    type="Symptom",
                    color="#f39c12",  # Amber/Orange
                    shape="diamond",
                    size=18
                )
                self.graph.add_edge(
                    sym,
                    d_name,
                    relation="INDICATES",
                    label="indicates",
                    color="#f39c12"
                )

            # Risk Factors -> increases risk of -> Disease
            for rf in disease.get("risk_factors", []):
                self.graph.add_node(
                    rf,
                    type="RiskFactor",
                    color="#9b59b6",  # Purple
                    shape="square",
                    size=16
                )
                self.graph.add_edge(
                    rf,
                    d_name,
                    relation="INCREASES_RISK_OF",
                    label="increases risk of",
                    color="#9b59b6"
                )

            # Disease -> treated by -> Medication
            for med in disease.get("standard_medications", []):
                m_name = med["name"]
                self.graph.add_node(
                    m_name,
                    type="Medication",
                    color="#3498db",  # Blue
                    shape="triangle",
                    size=20
                )
                self.graph.add_edge(
                    d_name,
                    m_name,
                    relation="TREATED_BY",
                    label="treated by",
                    default_dosage=med.get("default_dosage", ""),
                    default_time=med.get("default_time", ""),
                    instructions=med.get("instructions", ""),
                    color="#2ecc71"
                )

        # Add Contraindications: Medication -> contraindicated in -> Disease
        for c in self.raw_data.get("contraindications", []):
            med = c["medication"]
            dis = c["contraindicated_in_disease"]
            if not self.graph.has_node(med):
                self.graph.add_node(med, type="Medication", color="#3498db", shape="triangle", size=20)
            if not self.graph.has_node(dis):
                self.graph.add_node(dis, type="Disease", color="#e74c3c", shape="dot", size=25)

            self.graph.add_edge(
                med,
                dis,
                relation="CONTRAINDICATED_IN",
                label=f"CONTRAINDICATED ({c.get('severity', 'HIGH')})",
                severity=c.get("severity", "HIGH"),
                explanation=c.get("explanation", ""),
                color="#c0392b",
                dashes=True
            )

        # Add Drug Interactions: Drug A <-> Drug B
        for di in self.raw_data.get("drug_interactions", []):
            d_a = di["drug_a"]
            d_b = di["drug_b"]
            if not self.graph.has_node(d_a):
                self.graph.add_node(d_a, type="Medication", color="#3498db", shape="triangle", size=20)
            if not self.graph.has_node(d_b):
                self.graph.add_node(d_b, type="Medication", color="#3498db", shape="triangle", size=20)

            self.graph.add_edge(
                d_a,
                d_b,
                relation="INTERACTS_WITH",
                label=f"INTERACTS ({di.get('severity', 'HIGH')})",
                severity=di.get("severity", "HIGH"),
                clinical_effect=di.get("clinical_effect", ""),
                recommendation=di.get("recommendation", ""),
                color="#e67e22",
                dashes=True
            )
            # Bidirectional interaction
            self.graph.add_edge(
                d_b,
                d_a,
                relation="INTERACTS_WITH",
                label=f"INTERACTS ({di.get('severity', 'HIGH')})",
                severity=di.get("severity", "HIGH"),
                clinical_effect=di.get("clinical_effect", ""),
                recommendation=di.get("recommendation", ""),
                color="#e67e22",
                dashes=True
            )

    def get_all_diseases(self) -> List[str]:
        return [d["name"] for d in self.raw_data.get("diseases", [])]

    def get_all_symptoms(self) -> List[str]:
        symptoms = set()
        for d in self.raw_data.get("diseases", []):
            for s in d.get("symptoms", []):
                symptoms.add(s)
        return sorted(list(symptoms))

    def get_all_medications(self) -> List[str]:
        meds = set()
        for d in self.raw_data.get("diseases", []):
            for m in d.get("standard_medications", []):
                meds.add(m["name"])
        return sorted(list(meds))

    def match_diseases_by_symptoms(self, symptoms: List[str]) -> List[Dict[str, Any]]:
        """Identify candidate diseases based on overlapping reported symptoms."""
        normalized_symptoms = [s.strip().lower() for s in symptoms if s.strip()]
        candidates = []

        for disease in self.raw_data.get("diseases", []):
            d_name = disease["name"]
            d_symptoms = disease.get("symptoms", [])
            matched = []

            for d_sym in d_symptoms:
                for user_sym in normalized_symptoms:
                    if user_sym in d_sym.lower() or d_sym.lower() in user_sym:
                        matched.append(d_sym)
                        break

            if matched:
                score = len(matched) / max(len(d_symptoms), 1)
                candidates.append({
                    "disease": d_name,
                    "matched_symptoms": matched,
                    "total_disease_symptoms": len(d_symptoms),
                    "score": round(score, 2),
                    "description": disease.get("description", ""),
                    "category": disease.get("category", ""),
                    "standard_medications": disease.get("standard_medications", [])
                })

        # Sort by matched count then score
        candidates.sort(key=lambda x: (len(x["matched_symptoms"]), x["score"]), reverse=True)
        return candidates

    def check_contraindications(self, medication_name: str, existing_diseases: List[str]) -> List[Dict[str, Any]]:
        """Check if a medication is contraindicated in any of the patient's existing diseases."""
        flagged = []
        med_lower = medication_name.strip().lower()

        for c in self.raw_data.get("contraindications", []):
            if c["medication"].lower() == med_lower or med_lower in c["medication"].lower():
                for dis in existing_diseases:
                    if dis.strip().lower() in c["contraindicated_in_disease"].lower() or c["contraindicated_in_disease"].lower() in dis.strip().lower():
                        flagged.append({
                            "medication": c["medication"],
                            "disease": c["contraindicated_in_disease"],
                            "severity": c.get("severity", "CRITICAL"),
                            "explanation": c.get("explanation", "")
                        })
        return flagged

    def check_drug_interactions(self, candidate_medication: str, current_medications: List[str]) -> List[Dict[str, Any]]:
        """Check if candidate medication interacts with any of the patient's currently taken medications."""
        interactions = []
        cand_lower = candidate_medication.strip().lower()

        for di in self.raw_data.get("drug_interactions", []):
            drug_a = di["drug_a"].lower()
            drug_b = di["drug_b"].lower()

            for curr in current_medications:
                curr_lower = curr.strip().lower()
                # Check both directions
                if (cand_lower in drug_a and curr_lower in drug_b) or (cand_lower in drug_b and curr_lower in drug_a):
                    interactions.append({
                        "candidate_drug": candidate_medication,
                        "interacting_drug": curr,
                        "severity": di.get("severity", "HIGH"),
                        "clinical_effect": di.get("clinical_effect", ""),
                        "recommendation": di.get("recommendation", "")
                    })
        return interactions

    def build_patient_graph(
        self,
        patient_name: str,
        existing_diseases: List[str],
        current_medications: List[Dict[str, str]], # list of {name, dosage, timing}
        new_symptoms: List[str],
        candidate_diseases: List[Dict[str, Any]],
        recommended_medications: List[Dict[str, Any]],
        flagged_contraindications: List[Dict[str, Any]],
        flagged_interactions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Builds a custom Patient-Centric Subgraph showing the complete clinical reasoning trail:
        [Patient] -> [Existing Diseases] & [Current Medications with Dosage/Timing]
        [Patient] -> [Reported Symptoms] -> [Inferred Diseases] -> [Safe Recommended Medications]
        with RED warning edges for contraindications and drug interactions.
        """
        nodes = []
        edges = []
        added_node_ids = set()

        def add_node(node_id: str, label: str, group: str, color: str, shape: str = "dot", size: int = 20, info: str = ""):
            if node_id not in added_node_ids:
                nodes.append({
                    "id": node_id,
                    "label": label,
                    "group": group,
                    "color": color,
                    "shape": shape,
                    "size": size,
                    "title": info or label
                })
                added_node_ids.add(node_id)

        def add_edge(src: str, dst: str, label: str, color: str = "#95a5a6", dashes: bool = False, width: int = 2):
            edges.append({
                "from": src,
                "to": dst,
                "label": label,
                "color": {"color": color, "highlight": color},
                "dashes": dashes,
                "width": width,
                "arrows": "to"
            })

        # 1. Patient Node (Center)
        patient_id = f"Patient: {patient_name}"
        add_node(patient_id, f"👤 {patient_name}", "Patient", "#8e44ad", shape="circle", size=30, info=f"Patient: {patient_name}")

        # 2. Existing Diseases
        for dis in existing_diseases:
            if not dis or dis.lower() == "none":
                continue
            dis_id = f"ExistingDis: {dis}"
            add_node(dis_id, f"🏥 {dis}", "ExistingDisease", "#e67e22", shape="box", size=22, info=f"Pre-existing Chronic Condition: {dis}")
            add_edge(patient_id, dis_id, "has pre-existing condition", color="#e67e22", width=3)

        # 3. Current Medications with Dosage and Timing
        for med in current_medications:
            m_name = med.get("name", "")
            if not m_name:
                continue
            dosage = med.get("dosage", "N/A")
            timing = med.get("timing", "N/A")
            med_id = f"CurrentMed: {m_name}"
            label_text = f"💊 {m_name}\n({dosage} | {timing})"
            info_text = f"Current Medication: {m_name}<br>Dosage: {dosage}<br>Schedule: {timing}"
            add_node(med_id, label_text, "CurrentMedication", "#2980b9", shape="box", size=22, info=info_text)
            add_edge(patient_id, med_id, f"takes [{timing}]", color="#2980b9", width=2)

        # 4. Reported Symptoms
        for sym in new_symptoms:
            if not sym:
                continue
            sym_id = f"Symptom: {sym}"
            add_node(sym_id, f"⚠️ {sym}", "Symptom", "#f39c12", shape="ellipse", size=20, info=f"Reported New Symptom: {sym}")
            add_edge(patient_id, sym_id, "experiencing symptom", color="#f39c12", width=2)

            # Connect symptoms to inferred candidate diseases
            for cand in candidate_diseases:
                c_name = cand["disease"]
                if sym in cand.get("matched_symptoms", []):
                    c_id = f"CandidateDis: {c_name}"
                    add_edge(sym_id, c_id, "indicates", color="#f39c12", width=2)

        # 5. Candidate / Inferred Diseases
        for cand in candidate_diseases:
            c_name = cand["disease"]
            c_id = f"CandidateDis: {c_name}"
            match_info = f"Candidate Condition: {c_name}<br>Category: {cand.get('category')}<br>Confidence Match: {cand.get('score') * 100:.0f}%"
            add_node(c_id, f"🩺 {c_name}", "InferredDisease", "#d35400", shape="diamond", size=25, info=match_info)
            add_edge(patient_id, c_id, f"suspected ({cand.get('score') * 100:.0f}%)", color="#d35400", dashes=True, width=2)

        # 6. Recommended Safe Medications (with safe dosage & timing)
        for rec in recommended_medications:
            r_name = rec["name"]
            r_id = f"RecommendedMed: {r_name}"
            dosage = rec.get("dosage", "")
            timing = rec.get("timing", "")
            instructions = rec.get("instructions", "")
            label_text = f"✅ {r_name}\n({dosage} | {timing})"
            info_text = f"Safe Medication: {r_name}<br>Recommended Dosage: {dosage}<br>Timing: {timing}<br>Advice: {instructions}"
            add_node(r_id, label_text, "RecommendedMedication", "#27ae60", shape="box", size=25, info=info_text)

            # Link candidate disease to recommended medication
            cand_disease = rec.get("for_disease", "")
            if cand_disease:
                c_id = f"CandidateDis: {cand_disease}"
                add_edge(c_id, r_id, "treated by (safe)", color="#27ae60", width=3)
            else:
                add_edge(patient_id, r_id, "prescribed", color="#27ae60", width=3)

        # 7. Flagged Contraindications (Warning Red Edges)
        for contra in flagged_contraindications:
            un_med = contra.get("medication", "")
            un_dis = contra.get("disease", "")
            un_id = f"BlockedMed: {un_med}"
            dis_id = f"ExistingDis: {un_dis}"

            # Add node for blocked medication if not present
            add_node(
                un_id,
                f"❌ {un_med}\n(BLOCKED)",
                "BlockedMedication",
                "#c0392b",
                shape="box",
                size=22,
                info=f"CONTRAINDICATED in {un_dis}: {contra.get('explanation')}"
            )
            # Red warning edge to the existing disease
            if dis_id in added_node_ids:
                add_edge(un_id, dis_id, f"CONTRAINDICATED: {contra.get('severity')}", color="#c0392b", dashes=True, width=4)

        # 8. Flagged Drug Interactions (Warning Orange/Red Edges)
        for inter in flagged_interactions:
            c_drug = inter.get("candidate_drug", "")
            i_drug = inter.get("interacting_drug", "")
            c_drug_id = f"BlockedMed: {c_drug}"
            curr_med_id = f"CurrentMed: {i_drug}"

            add_node(
                c_drug_id,
                f"⚠️ {c_drug}\n(INTERACTION RISK)",
                "InteractingMedication",
                "#e74c3c",
                shape="box",
                size=22,
                info=f"INTERACTS with {i_drug}: {inter.get('clinical_effect')}<br>Action: {inter.get('recommendation')}"
            )
            if curr_med_id in added_node_ids:
                add_edge(
                    c_drug_id,
                    curr_med_id,
                    f"INTERACTS ({inter.get('severity')})",
                    color="#e74c3c",
                    dashes=True,
                    width=4
                )

        return {
            "nodes": nodes,
            "edges": edges,
            "summary": {
                "patient": patient_name,
                "existing_diseases": existing_diseases,
                "current_medications": current_medications,
                "symptoms": new_symptoms,
                "candidate_diseases_count": len(candidate_diseases),
                "safe_medications_count": len(recommended_medications),
                "contraindications_count": len(flagged_contraindications),
                "drug_interactions_count": len(flagged_interactions)
            }
        }

knowledge_graph = HealthcareKnowledgeGraph()
