import math
import numpy as np
from scipy import stats

def precision_at_k(ranked_doc_ids: list[str], relevant_docs: dict, k: int = 10) -> float:
    top_k = ranked_doc_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_docs)
    return hits / k

def reciprocal_rank(ranked_doc_ids: list[str], relevant_docs: dict, k: int = 10) -> float:
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_docs:
            return 1.0 / idx
    return 0.0

def average_precision(ranked_doc_ids: list[str], relevant_docs: dict, k: int = 10) -> float:
    if not relevant_docs:
        return 0.0
    hits = 0
    sum_precisions = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_docs:
            hits += 1
            sum_precisions += hits / idx
    return sum_precisions / min(len(relevant_docs), k)

def ndcg_at_k(ranked_doc_ids: list[str], relevant_docs: dict, k: int = 10) -> float:
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        rel = relevant_docs.get(doc_id, 0)
        if rel > 0:
            dcg += (2 ** rel - 1) / math.log2(idx + 1)

    ideal_rels = sorted(relevant_docs.values(), reverse=True)[:k]
    idcg = sum((2 ** rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    return dcg / idcg if idcg > 0 else 0.0

def evaluate_query(ranked_doc_ids: list[str], relevant_docs: dict, k: int = 10) -> dict:
    return {
        f"nDCG@{k}": ndcg_at_k(ranked_doc_ids, relevant_docs, k),
        f"MAP@{k}": average_precision(ranked_doc_ids, relevant_docs, k),
        f"MRR@{k}": reciprocal_rank(ranked_doc_ids, relevant_docs, k),
        f"P@{k}": precision_at_k(ranked_doc_ids, relevant_docs, k),
    }

def paired_t_test(scores_baseline: list[float], scores_modern: list[float]) -> dict:
    t_stat, p_val = stats.ttest_rel(scores_modern, scores_baseline)
    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_val),
        "significant_at_0_05": bool(p_val < 0.05),
    }
