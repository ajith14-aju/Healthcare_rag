import logging
from typing import Optional, Dict, Any, List
from backend.config import settings

logger = logging.getLogger(__name__)

class Neo4jClient:
    """Official Neo4j Driver Client for Healthcare Graph RAG."""

    def __init__(self):
        self._driver = None
        self._connected = False
        self._init_connection()

    def _init_connection(self):
        if not settings.NEO4J_ENABLED:
            self._connected = False
            logger.info("Neo4j is not enabled in settings. Running with high-performance embedded NetworkX graph engine.")
            return

        try:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                settings.NEO4J_URI,
                auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
                connection_timeout=2.0
            )
            # Verify connectivity
            self._driver.verify_connectivity()
            self._connected = True
            logger.info("Connected successfully to Neo4j database.")
        except Exception as e:
            self._connected = False
            logger.info(f"Neo4j connection not active ({e}). Operating in NetworkX hybrid mode.")

    @property
    def is_connected(self) -> bool:
        return self._connected

    def close(self):
        if self._driver:
            self._driver.close()

    def run_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Execute a Cypher query on Neo4j."""
        if not self._connected or not self._driver:
            return []
        try:
            with self._driver.session() as session:
                result = session.run(query, parameters or {})
                return [record.data() for record in result]
        except Exception as e:
            logger.error(f"Error executing Neo4j Cypher query: {e}")
            return []

    def sync_ontology_to_neo4j(self, knowledge_data: Dict[str, Any]):
        """Populate Neo4j with diseases, symptoms, medications, contraindications, and interactions."""
        if not self._connected:
            return False

        # Create Disease, Symptom, Medication, RiskFactor nodes and relationships
        for disease in knowledge_data.get("diseases", []):
            d_name = disease["name"]
            category = disease.get("category", "")
            desc = disease.get("description", "")

            # Disease node
            self.run_query(
                """
                MERGE (d:Disease {name: $name})
                SET d.category = $category, d.description = $desc
                """,
                {"name": d_name, "category": category, "desc": desc}
            )

            # Symptoms
            for sym in disease.get("symptoms", []):
                self.run_query(
                    """
                    MERGE (s:Symptom {name: $s_name})
                    MERGE (d:Disease {name: $d_name})
                    MERGE (s)-[:INDICATES]->(d)
                    """,
                    {"s_name": sym, "d_name": d_name}
                )

            # Risk Factors
            for rf in disease.get("risk_factors", []):
                self.run_query(
                    """
                    MERGE (r:RiskFactor {name: $rf_name})
                    MERGE (d:Disease {name: $d_name})
                    MERGE (r)-[:INCREASES_RISK_OF]->(d)
                    """,
                    {"rf_name": rf, "d_name": d_name}
                )

            # Medications
            for med in disease.get("standard_medications", []):
                m_name = med["name"]
                dosage = med.get("default_dosage", "")
                timing = med.get("default_time", "")
                instructions = med.get("instructions", "")
                self.run_query(
                    """
                    MERGE (m:Medication {name: $m_name})
                    MERGE (d:Disease {name: $d_name})
                    MERGE (d)-[t:TREATED_BY]->(m)
                    SET t.default_dosage = $dosage, t.default_time = $timing, t.instructions = $instructions
                    """,
                    {"m_name": m_name, "d_name": d_name, "dosage": dosage, "timing": timing, "instructions": instructions}
                )

        # Contraindications
        for c in knowledge_data.get("contraindications", []):
            self.run_query(
                """
                MERGE (m:Medication {name: $med})
                MERGE (d:Disease {name: $dis})
                MERGE (m)-[rel:CONTRAINDICATED_IN]->(d)
                SET rel.severity = $sev, rel.explanation = $exp
                """,
                {"med": c["medication"], "dis": c["contraindicated_in_disease"], "sev": c["severity"], "exp": c["explanation"]}
            )

        # Drug interactions
        for di in knowledge_data.get("drug_interactions", []):
            self.run_query(
                """
                MERGE (m1:Medication {name: $d_a})
                MERGE (m2:Medication {name: $d_b})
                MERGE (m1)-[rel:INTERACTS_WITH]->(m2)
                SET rel.severity = $sev, rel.clinical_effect = $effect, rel.recommendation = $rec
                """,
                {"d_a": di["drug_a"], "d_b": di["drug_b"], "sev": di["severity"], "effect": di["clinical_effect"], "rec": di["recommendation"]}
            )

        return True

neo4j_client = Neo4jClient()
