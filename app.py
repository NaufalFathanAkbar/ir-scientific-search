import streamlit as st
from src.data_loader import load_scifact
from src.pipeline import MultiStageSearchEngine

st.set_page_config(page_title="SciSearch — Multi-Stage Scientific Search", layout="wide")

@st.cache_resource
def init_engine():
    corpus, queries, qrels = load_scifact(data_dir="data", split="test")
    engine = MultiStageSearchEngine(corpus=corpus, k1=1.5, b=0.75)
    return engine, corpus, queries

st.title("Mesin Pencari Artikel Ilmiah (Multi-Stage Ranking)")
st.caption("Pipeline: Stage 1 Lexical Retrieval (BM25) + Stage 2 Neural Re-Ranking (Cross-Encoder MiniLM) | Korpus: BEIR SciFact (5.183 Artikel)")

engine, corpus, sample_queries = init_engine()

with st.sidebar:
    st.header("Pengaturan Pencarian")
    mode = st.radio(
        "Metode Retrieval:",
        ["Multi-Stage (BM25 + Cross-Encoder)", "Baseline (BM25 Only)"]
    )
    candidate_k = st.slider("Jumlah Kandidat Stage 1 (BM25 Top-N):", 10, 100, 30, step=10)
    top_k = st.slider("Jumlah Hasil Akhir (Top-K):", 3, 15, 5)

    st.markdown("---")
    st.subheader("Contoh Kueri Uji")
    example_list = list(sample_queries.values())[:5]
    selected_example = st.selectbox("Pilih contoh kueri:", [""] + example_list)

default_q = (
    selected_example if selected_example
    else "Microglia are an innate immune cell type of the central nervous system."
)

query_input = st.text_input("Masukkan kueri atau klaim ilmiah (Bahasa Inggris):", value=default_q)

if st.button("Cari Artikel", type="primary") and query_input.strip():
    with st.spinner("Mencari dan melakukan re-ranking neural..."):
        if mode.startswith("Multi-Stage"):
            output = engine.search_multistage(query_input, candidate_k=candidate_k, top_k=top_k)
        else:
            output = engine.search_bm25_only(query_input, top_k=top_k)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Waktu Proses", f"{output['total_latency_ms']:.2f} ms")
    c2.metric("Latensi Stage 1 (BM25)", f"{output['bm25_latency_ms']:.2f} ms")
    c3.metric("Latensi Stage 2 (Re-ranker)", f"{output['rerank_latency_ms']:.2f} ms")

    st.subheader(f"Top-{top_k} Artikel Paling Relevan")
    for rank, doc in enumerate(output["results"], start=1):
        with st.container(border=True):
            score_label = (
                f"Re-rank Score: {doc['rerank_score']:.4f} | BM25: {doc['bm25_score']:.2f}"
                if "rerank_score" in doc
                else f"BM25 Score: {doc['bm25_score']:.2f}"
            )
            pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{doc['doc_id']}/"
            title_clean = doc["title"].strip()
            st.markdown(f"### [#{rank} — {title_clean}]({pubmed_url})")
            st.caption(f"PubMed Doc ID: {doc['doc_id']} | {score_label} | Klik judul untuk buka artikel asli")
            st.write(doc["text"])