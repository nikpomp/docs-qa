"""Keyword, vector and hybrid retrieval."""
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.db import Chunk
from app.llm import LLMClient

CANDIDATES = 30
RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float


class SearchIndex:
    """Vectors are held in memory, which is fine for thousands of chunks.

    Vectors come from an embedding API when the index was built with one, and
    otherwise from LSA (TF-IDF reduced with SVD) fitted on the corpus itself.
    """

    def __init__(self, db: Session, embedder: LLMClient | None = None):
        self.chunks = {c.id: c for c in db.scalars(select(Chunk).order_by(Chunk.id))}
        if not self.chunks:
            raise ValueError("The index is empty. Run: python -m app.index FOLDER")
        self.ids = np.array(list(self.chunks))
        stored = [c.embedding for c in self.chunks.values()]
        self.embedder = embedder if embedder and all(stored) else None
        if self.embedder:
            matrix = np.array(stored, dtype=float)
            self.matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        else:
            texts = [f"{c.heading}\n{c.text}" for c in self.chunks.values()]
            tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", token_pattern=r"[A-Za-z_]\w+")
            size = min(200, len(texts) - 1, len(tfidf.fit(texts).vocabulary_) - 1)
            self.lsa = make_pipeline(tfidf, TruncatedSVD(max(1, size), random_state=0), Normalizer(copy=False))
            self.matrix = self.lsa.fit_transform(texts)

    def keyword(self, db: Session, question: str) -> list[tuple[int, float]]:
        # Join the terms with OR: a natural question rarely has every word in one passage.
        terms = db.scalar(select(func.array_to_string(func.tsvector_to_array(func.to_tsvector("english", question)), " | ")))
        if not terms:
            return []
        rows = db.execute(text(
            "SELECT id, ts_rank_cd(search, q, 1) AS rank FROM chunks, to_tsquery('simple', :terms) q "
            "WHERE search @@ q ORDER BY rank DESC, id LIMIT :n"), {"terms": terms, "n": CANDIDATES})
        return [(row.id, float(row.rank)) for row in rows]

    def vector(self, question: str) -> list[tuple[int, float]]:
        if self.embedder:
            query = np.array(self.embedder.embed([question])[0])
            query = query / np.linalg.norm(query)
        else:
            query = self.lsa.transform([question])[0]
        scores = self.matrix @ query
        order = np.argsort(-scores, kind="stable")[:CANDIDATES]
        return [(int(self.ids[i]), float(scores[i])) for i in order if scores[i] > 0]

    def search(self, db: Session, question: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        if mode == "keyword":
            ranked = self.keyword(db, question)
        elif mode == "vector":
            ranked = self.vector(question)
        else:
            # Reciprocal rank fusion: combine positions, since the raw scores are not comparable.
            fused: dict[int, float] = {}
            for results in (self.keyword(db, question), self.vector(question)):
                for rank, (chunk_id, _) in enumerate(results, start=1):
                    fused[chunk_id] = fused.get(chunk_id, 0) + 1 / (RRF_K + rank)
            ranked = sorted(fused.items(), key=lambda item: -item[1])
        return [Hit(self.chunks[chunk_id], score) for chunk_id, score in ranked[:k]]
