import time
from rank_bm25 import BM25Okapi
from src.preprocessing import preprocess_text

class BM25Retriever:
    """Stage 1: Lexical Retrieval menggunakan BM25Okapi."""

    def __init__(self, corpus: dict, k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.doc_ids = list(corpus.keys())
        self.k1 = k1
        self.b = b

        # Bangun indeks tokenisasi & inverted index BM25
        self.tokenized_corpus = [
            preprocess_text(corpus[doc_id]["full_text"]) for doc_id in self.doc_ids
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)

    def search(self, query: str, top_k: int = 50):
        start_time = time.perf_counter()
        query_tokens = preprocess_text(query)
        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]

        results = []
        for idx in ranked_indices:
            doc_id = self.doc_ids[idx]
            results.append({
                "doc_id": doc_id,
                "title": self.corpus[doc_id]["title"],
                "text": self.corpus[doc_id]["text"],
                "full_text": self.corpus[doc_id]["full_text"],
                "bm25_score": float(scores[idx]),
                "score": float(scores[idx]),
            })

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return results, latency_ms
