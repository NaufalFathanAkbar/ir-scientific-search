from datasets import load_dataset

def load_scifact(data_dir="data", split="test"):
    corpus_ds = load_dataset("BeIR/scifact", "corpus", split="corpus")
    corpus = {}
    for row in corpus_ds:
        doc_id = str(row["_id"])
        title = row.get("title", "") or ""
        text = row.get("text", "") or ""
        corpus[doc_id] = {
            "title": title,
            "text": text,
            "full_text": f"{title}. {text}".strip()
        }

    queries_ds = load_dataset("BeIR/scifact", "queries", split="queries")
    queries = {str(row["_id"]): row["text"] for row in queries_ds}

    qrels_ds = load_dataset("BeIR/scifact-qrels", split=split)
    qrels = {}
    for row in qrels_ds:
        score = int(row["score"])
        if score > 0:
            qid = str(row["query-id"])
            docid = str(row["corpus-id"])
            qrels.setdefault(qid, {})[docid] = score

    filtered_queries = {qid: queries[qid] for qid in qrels if qid in queries}
    return corpus, filtered_queries, qrels