from src.data_loader import load_scifact

if __name__ == "__main__":
    corpus, queries, qrels = load_scifact(data_dir="data", split="test")
    print(f"Total dokumen korpus : {len(corpus)}")
    print(f"Total kueri uji      : {len(queries)}")
    sample_id = next(iter(corpus))
    print("Contoh dokumen       :", corpus[sample_id]["title"])
