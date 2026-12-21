import time
import torch
from sentence_transformers import CrossEncoder

class NeuralCrossEncoderReranker:
    """Stage 2: Neural Re-ranking menggunakan Cross-Encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = model_name
        self.device = device
        self.model = CrossEncoder(model_name, max_length=512, device=device)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 10):
        if not candidates:
            return [], 0.0

        start_time = time.perf_counter()
        pairs = [(query, doc["full_text"]) for doc in candidates]
        ce_scores = self.model.predict(pairs)

        reranked = []
        for doc, score in zip(candidates, ce_scores):
            item = doc.copy()
            item["rerank_score"] = float(score)
            item["score"] = float(score)
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return reranked[:top_k], latency_ms
