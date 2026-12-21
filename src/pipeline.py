from src.bm25_retriever import BM25Retriever
from src.reranker import NeuralCrossEncoderReranker

class MultiStageSearchEngine:
    """Pipeline lengkap Multi-Stage Ranking (Stage 1 BM25 -> Stage 2 Cross-Encoder)."""

    def __init__(self, corpus: dict, k1: float = 1.5, b: float = 0.75,
                 reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.bm25 = BM25Retriever(corpus, k1=k1, b=b)
        self.reranker = NeuralCrossEncoderReranker(model_name=reranker_model)

    def search_bm25_only(self, query: str, top_k: int = 10):
        results, latency_ms = self.bm25.search(query, top_k=top_k)
        return {
            "results": results,
            "bm25_latency_ms": latency_ms,
            "rerank_latency_ms": 0.0,
            "total_latency_ms": latency_ms,
        }

    def search_multistage(self, query: str, candidate_k: int = 50, top_k: int = 10):
        candidates, bm25_ms = self.bm25.search(query, top_k=candidate_k)
        reranked, rerank_ms = self.reranker.rerank(query, candidates, top_k=top_k)
        return {
            "results": reranked,
            "bm25_latency_ms": bm25_ms,
            "rerank_latency_ms": rerank_ms,
            "total_latency_ms": bm25_ms + rerank_ms,
        }
