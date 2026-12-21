import json
import os
import random
import tracemalloc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from src.data_loader import load_scifact
from src.pipeline import MultiStageSearchEngine
from src.evaluator import evaluate_query, paired_t_test

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def first_relevant_rank(ranked_doc_ids: list[str], relevant_docs: dict) -> int | None:
    """Mengembalikan peringkat (1-indexed) dokumen relevan pertama, atau None jika tidak ditemukan."""
    for idx, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_docs:
            return idx
    return None


def main():
    os.makedirs("results", exist_ok=True)
    tracemalloc.start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    corpus, queries, qrels = load_scifact(data_dir="data", split="test")

    # Menggunakan seluruh 300 kueri uji SciFact (melebihi syarat minimal 20 kueri)
    query_ids = sorted(list(queries.keys()))
    engine = MultiStageSearchEngine(corpus=corpus, k1=1.5, b=0.75)

    bm25_records = []
    multi_records = []
    per_query_rows = []
    error_cases = []

    win_count = 0
    tie_count = 0
    loss_count = 0

    for qid in tqdm(query_ids, desc="Mengevaluasi Kueri Uji"):
        qtext = queries[qid]
        rel_docs = qrels[qid]

        # Ambil Top-50 BM25 agar bisa mengecek apakah dokumen target lolos Stage 1
        res_bm25_50 = engine.search_bm25_only(qtext, top_k=50)
        res_multi = engine.search_multistage(qtext, candidate_k=50, top_k=10)

        ids_bm25_50 = [d["doc_id"] for d in res_bm25_50["results"]]
        ids_bm25_10 = ids_bm25_50[:10]
        ids_multi_10 = [d["doc_id"] for d in res_multi["results"]]

        m_bm25 = evaluate_query(ids_bm25_10, rel_docs, k=10)
        m_bm25["latency_ms"] = res_bm25_50["total_latency_ms"]
        bm25_records.append(m_bm25)

        m_multi = evaluate_query(ids_multi_10, rel_docs, k=10)
        m_multi["latency_ms"] = res_multi["total_latency_ms"]
        multi_records.append(m_multi)

        delta_ndcg = m_multi["nDCG@10"] - m_bm25["nDCG@10"]
        if delta_ndcg > 1e-9:
            status = "Multi-Stage Lebih Baik"
            win_count += 1
        elif delta_ndcg < -1e-9:
            status = "BM25 Lebih Baik"
            loss_count += 1
        else:
            status = "Seri (Keduanya Gagal)" if m_multi["nDCG@10"] == 0.0 else "Seri"
            tie_count += 1

        rank_bm25 = first_relevant_rank(ids_bm25_10, rel_docs)
        rank_multi = first_relevant_rank(ids_multi_10, rel_docs)
        in_stage1_top50 = any(doc_id in rel_docs for doc_id in ids_bm25_50)

        per_query_rows.append({
            "query_id": qid,
            "query": qtext,
            "bm25_nDCG@10": round(m_bm25["nDCG@10"], 4),
            "multistage_nDCG@10": round(m_multi["nDCG@10"], 4),
            "delta_nDCG@10": round(delta_ndcg, 4),
            "bm25_first_rel_rank": rank_bm25 if rank_bm25 is not None else ">10",
            "multistage_first_rel_rank": rank_multi if rank_multi is not None else ">10",
            "bm25_latency_ms": round(m_bm25["latency_ms"], 2),
            "multistage_latency_ms": round(m_multi["latency_ms"], 2),
            "bm25_top1_title": res_bm25_50["results"][0]["title"] if res_bm25_50["results"] else "",
            "multistage_top1_title": res_multi["results"][0]["title"] if res_multi["results"] else "",
            "in_stage1_top50": in_stage1_top50,
            "status": status,
        })

        # Analisis error yang lebih akurat (membedakan error Stage 1 vs Stage 2)
        if m_multi["nDCG@10"] == 0.0 and len(error_cases) < 10:
            cause = (
                "Kegagalan Reranking Stage 2 (dokumen target masuk Top-50 BM25, tetapi tergeser keluar Top-10 oleh Cross-Encoder)"
                if in_stage1_top50
                else "Kegagalan Recall Stage 1 (BM25 tidak menjaring dokumen target di Top-50 karena vocabulary mismatch)"
            )
            error_cases.append({
                "query_id": qid,
                "query": qtext,
                "expected_doc_ids": list(rel_docs.keys()),
                "in_stage1_top50": in_stage1_top50,
                "bm25_top1": res_bm25_50["results"][0]["title"] if res_bm25_50["results"] else "",
                "multistage_top1": res_multi["results"][0]["title"] if res_multi["results"] else "",
                "note": cause,
            })

    df_bm25 = pd.DataFrame(bm25_records)
    df_multi = pd.DataFrame(multi_records)
    df_per_query = pd.DataFrame(per_query_rows)

    # 1. Simpan ringkasan agregat 300 kueri
    summary = pd.DataFrame({
        "Metrik": ["nDCG@10", "MAP@10", "MRR@10", "P@10", "Latensi Rata-rata (ms/kueri)"],
        "Stage 1: BM25 (Baseline)": [
            df_bm25["nDCG@10"].mean(),
            df_bm25["MAP@10"].mean(),
            df_bm25["MRR@10"].mean(),
            df_bm25["P@10"].mean(),
            df_bm25["latency_ms"].mean(),
        ],
        "Stage 1+2: BM25 + Cross-Encoder": [
            df_multi["nDCG@10"].mean(),
            df_multi["MAP@10"].mean(),
            df_multi["MRR@10"].mean(),
            df_multi["P@10"].mean(),
            df_multi["latency_ms"].mean(),
        ],
    })
    summary["Selisih / Peningkatan"] = (
        summary["Stage 1+2: BM25 + Cross-Encoder"] - summary["Stage 1: BM25 (Baseline)"]
    )
    summary.to_csv("results/evaluation_summary.csv", index=False)

    # 2. Simpan hasil seluruh 300 kueri & sampel terkurasi 20 kueri untuk laporan
    df_per_query.to_csv("results/per_query_all_300.csv", index=False)

    top_wins = df_per_query[df_per_query["delta_nDCG@10"] > 0].sort_values(
        by="delta_nDCG@10", ascending=False
    ).head(12)
    perfect_ties = df_per_query[
        (df_per_query["bm25_nDCG@10"] == 1.0) & (df_per_query["multistage_nDCG@10"] == 1.0)
    ].head(4)
    losses = df_per_query[df_per_query["delta_nDCG@10"] < 0].sort_values(
        by="delta_nDCG@10", ascending=True
    ).head(2)
    both_fail = df_per_query[
        (df_per_query["bm25_nDCG@10"] == 0.0) & (df_per_query["multistage_nDCG@10"] == 0.0)
    ].head(2)

    sample_20 = pd.concat([top_wins, perfect_ties, losses, both_fail]).drop_duplicates(subset=["query_id"])
    if len(sample_20) < 20:
        remaining = df_per_query[~df_per_query["query_id"].isin(sample_20["query_id"])].head(20 - len(sample_20))
        sample_20 = pd.concat([sample_20, remaining])
    sample_20 = sample_20.head(20).reset_index(drop=True)
    sample_20.to_csv("results/sample_20_queries_comparison.csv", index=False)

    # 3. Uji signifikansi statistik (Paired t-test)
    sig_results = {
        metric: paired_t_test(df_bm25[metric].tolist(), df_multi[metric].tolist())
        for metric in ["nDCG@10", "MAP@10", "MRR@10", "P@10"]
    }
    with open("results/significance_test.json", "w", encoding="utf-8") as f:
        json.dump(sig_results, f, indent=2)

    with open("results/error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(error_cases, f, indent=2)

    # 4. Statistik Win/Tie/Loss & Kebutuhan Memori
    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_gpu_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    extra_stats = {
        "total_queries": len(query_ids),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "win_multistage": win_count,
        "tie": tie_count,
        "loss_bm25_better": loss_count,
        "peak_python_ram_mb": round(peak_ram_bytes / (1024 ** 2), 2),
        "peak_gpu_vram_mb": peak_gpu_mb,
    }
    with open("results/memory_and_winloss.json", "w", encoding="utf-8") as f:
        json.dump(extra_stats, f, indent=2)

    print("\n=== RINGKASAN EVALUASI (300 KUERI) ===")
    print(summary.to_string(index=False))
    print("\n=== STATISTIK WIN / TIE / LOSS & MEMORI ===")
    print(json.dumps(extra_stats, indent=2))
    print("\n=== UJI SIGNIFIKANSI (PAIRED T-TEST) ===")
    print(json.dumps(sig_results, indent=2))

    # Grafik 1: Perbandingan Efektivitas
    metrics_plot = ["nDCG@10", "MAP@10", "MRR@10", "P@10"]
    x = np.arange(len(metrics_plot))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, [df_bm25[m].mean() for m in metrics_plot], width, label="BM25 (Baseline)", color="#4C72B0")
    ax.bar(x + width / 2, [df_multi[m].mean() for m in metrics_plot], width, label="BM25 + Cross-Encoder", color="#DD8452")
    ax.set_ylabel("Skor Rata-rata")
    ax.set_title("Perbandingan Efektivitas Retrieval (BEIR SciFact - 300 Kueri)")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_plot)
    ax.set_ylim(0, 1.0)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/effectiveness_comparison.png", dpi=200)
    plt.close()

    # Grafik 2: Trade-off Latensi vs nDCG@10
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter([df_bm25["latency_ms"].mean()], [df_bm25["nDCG@10"].mean()], s=150, color="#4C72B0", label="BM25 Only")
    ax.scatter([df_multi["latency_ms"].mean()], [df_multi["nDCG@10"].mean()], s=150, color="#DD8452", label="Multi-Stage (BM25 + Cross-Encoder)")
    ax.set_xlabel("Latensi Rata-rata per Kueri (ms)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Trade-off Efektivitas (nDCG@10) vs Biaya Komputasi (Latensi)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/latency_tradeoff.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()