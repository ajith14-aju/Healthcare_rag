import re
import math
import logging
from typing import List, Dict, Any, Tuple
from pathlib import Path
from backend.config import settings

logger = logging.getLogger(__name__)

class HealthcareVectorStore:
    """
    Vector Retrieval Engine for Healthcare Graph RAG (Stack Requirement #4: Vector DB).
    Provides chunking, embedding index, and cosine similarity semantic retrieval over clinical monographs.
    """

    def __init__(self):
        self.documents: List[Dict[str, Any]] = []
        self.vocabulary: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_vectors: List[Dict[str, float]] = []
        self._load_and_index_corpus()

    def _load_and_index_corpus(self):
        """Loads medical corpus text, chunks by sections, and indexes for vector similarity."""
        if not settings.CORPUS_TXT.exists():
            logger.warning(f"Corpus file not found at {settings.CORPUS_TXT}")
            return

        with open(settings.CORPUS_TXT, "r", encoding="utf-8") as f:
            content = f.read()

        # Split into chapters / sections
        sections = re.split(r'\n(?=## CHAPTER|\n## )', content)
        for idx, sec in enumerate(sections):
            text = sec.strip()
            if not text:
                continue
            # Extract title if present
            lines = text.split("\n")
            title = lines[0].replace("#", "").strip() if lines else f"Document {idx+1}"
            self.documents.append({
                "id": f"doc_{idx}",
                "title": title,
                "content": text,
                "tokens": self._tokenize(text)
            })

        self._build_vector_index()
        logger.info(f"Vector DB indexed {len(self.documents)} clinical document sections.")

    def _tokenize(self, text: str) -> List[str]:
        """Normalize and tokenize text into lowercase word tokens."""
        clean = re.sub(r'[^a-zA-Z0-9\s]', ' ', text.lower())
        return [word for word in clean.split() if len(word) > 2]

    def _build_vector_index(self):
        """Build TF-IDF vector space model across all document chunks."""
        num_docs = len(self.documents)
        if num_docs == 0:
            return

        # Document frequencies
        df = {}
        for doc in self.documents:
            unique_terms = set(doc["tokens"])
            for term in unique_terms:
                df[term] = df.get(term, 0) + 1

        # Calculate IDF
        self.idf = {term: math.log((num_docs + 1) / (count + 1)) + 1.0 for term, count in df.items()}

        # Compute document vectors (TF * IDF) with L2 normalization
        self.doc_vectors = []
        for doc in self.documents:
            tf = {}
            for t in doc["tokens"]:
                tf[t] = tf.get(t, 0) + 1

            vec = {}
            norm_sq = 0.0
            for term, count in tf.items():
                weight = (1 + math.log(count)) * self.idf.get(term, 1.0)
                vec[term] = weight
                norm_sq += weight * weight

            norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
            for term in vec:
                vec[term] /= norm

            self.doc_vectors.append(vec)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Perform cosine similarity vector retrieval against document corpus."""
        query_tokens = self._tokenize(query)
        if not query_tokens or not self.doc_vectors:
            return []

        # Build query vector
        q_tf = {}
        for t in query_tokens:
            q_tf[t] = q_tf.get(t, 0) + 1

        q_vec = {}
        norm_sq = 0.0
        for term, count in q_tf.items():
            if term in self.idf:
                weight = (1 + math.log(count)) * self.idf[term]
                q_vec[term] = weight
                norm_sq += weight * weight

        norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
        for term in q_vec:
            q_vec[term] /= norm

        # Compute cosine similarity
        scores = []
        for idx, doc_vec in enumerate(self.doc_vectors):
            dot_product = sum(weight * doc_vec.get(term, 0.0) for term, weight in q_vec.items())
            if dot_product > 0.01:
                scores.append((idx, dot_product))

        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in scores[:top_k]:
            doc = self.documents[idx]
            results.append({
                "id": doc["id"],
                "title": doc["title"],
                "content": doc["content"],
                "similarity_score": round(score, 3)
            })

        return results

vector_store = HealthcareVectorStore()
