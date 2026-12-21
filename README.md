# Mesin Pencari Artikel Ilmiah dengan Multi-Stage Ranking (BM25 + Cross-Encoder)

Repositori Final Project Mata Kuliah **Information Retrieval** — Program Studi Sarjana (S1) Informatika, Fakultas Ilmu Komputer, Universitas Pembangunan Nasional "Veteran" Jawa Timur (Kelompok 12).

**Tautan Notebook Eksperimen (Google Colab):**  
[Artikel Ilmiah Kelompok 12 — Google Colab](https://www.google.com/search?q=https%3A%2F%2Fcolab.research.google.com%2Fdrive%2F1FlakeWVRYx7zU7ODZ4VJhJ_AdGueUwOo)

## Anggota Kelompok & Pembagian Tugas

| No | Nama Anggota | Peran (Role) | Modul / Berkas Tanggung Jawab |
| :--- | :--- | :--- | :--- |
| 1 | **Muhammad Khairul Fakih** | Project Lead & Modern IR Engineer | `src/reranker.py`, `src/pipeline.py`, `README.md`, `requirements.txt` |
| 2 | **Achmad Afrian Eka Fitra** | Data Engineer & Preprocessing | `src/data_loader.py`, `src/preprocessing.py`, `scripts/download_corpus.py` |
| 3 | **Nur Azizah Dwi Kartini Putri** | Evaluator & Report Lead | `src/evaluator.py`, `scripts/run_evaluation.py`, `notebooks/Artikel Ilmiah.ipynb`, `results/`, Laporan Kelompok |
| 4 | **Naufal Fathan Akbar** | Baseline IR & UI Developer | `src/bm25_retriever.py`, `src/__init__.py`, `app.py`, Slide Presentasi |

## Arsitektur Sistem

Sistem menerapkan pendekatan **Multi-Stage Retrieval & Ranking** untuk mengatasi kesenjangan kosakata (*vocabulary mismatch*) pada pencarian artikel ilmiah sekaligus menjaga efisiensi komputasi:

1. **Korpus**: **BEIR SciFact** (5.183 judul dan abstrak artikel ilmiah biomedis berlisensi terbuka dari PubMed, beserta 300 kueri uji dan *relevance judgements* / `qrels` baku). Rata-rata panjang dokumen berada di bawah 350 token (< 512 token batas maksimum MiniLM), sehingga tidak memerlukan *chunking*.
2. **Praproses Teks (`src/preprocessing.py`)**: *Case folding* (*lowercasing*), penghapusan karakter non-alfanumerik dengan regex, tokenisasi berbasis spasi, serta penghapusan *stopwords* bahasa Inggris (NLTK).
3. **Stage 1 — Lexical Retrieval (`src/bm25_retriever.py`)**: Menggunakan `BM25Okapi` ($k_1 = 1.5, b = 0.75$) untuk menyaring 5.183 dokumen menjadi **Top-50 kandidat** (pada evaluasi) atau **Top-N** (dapat diatur di UI) dalam hitungan milidetik.
4. **Stage 2 — Neural Re-Ranking (`src/reranker.py`)**: Menggunakan model Cross-Encoder pra-latih `cross-encoder/ms-marco-MiniLM-L-6-v2` (`max_length=512`) untuk menilai pasangan `(query, title + abstract)` melalui mekanisme *self-attention* penuh dan menyusun peringkat **Top-10 / Top-K** akhir.
5. **Antarmuka Pencarian (`app.py`)**: Aplikasi web interaktif berbasis **Streamlit** dengan pilihan mode *Baseline (BM25 Only)* vs *Multi-Stage (BM25 + Cross-Encoder)*, pengaturan parameter Top-N dan Top-K, rincian latensi per tahap, serta tautan rujukan langsung ke repositori resmi NIH PubMed (`https://pubmed.ncbi.nlm.nih.gov/{doc_id}/`).

## Ringkasan Hasil Evaluasi (300 Kueri Uji BEIR SciFact)

Evaluasi dilakukan secara terukur pada seluruh 300 kueri uji SciFact (`RANDOM_SEED = 42`, GPU NVIDIA T4 di Google Colab):

| Metrik | Stage 1: BM25 (Baseline) | Stage 1+2: BM25 + Cross-Encoder | Selisih / Peningkatan | Paired t-test (*p-value*) |
| :--- | :---: | :---: | :---: | :---: |
| **nDCG@10** | 0,6427 | **0,6757** | +0,0330 | 0,0417 (Signifikan, $p < 0,05$) |
| **MAP@10** | 0,5998 | **0,6342** | +0,0344 | 0,0506 |
| **MRR@10** | 0,6100 | **0,6491** | +0,0391 | 0,0318 (Signifikan, $p < 0,05$) |
| **P@10** | 0,0843 | **0,0887** | +0,0043 | 0,0632 |
| **Latensi Rata-rata (GPU T4)** | **27,35 ms** | 310,05 ms | +282,70 ms | — |

- **Win / Tie / Loss (300 kueri)**: Multi-Stage lebih baik pada **62 kueri**, seri pada **190 kueri**, dan BM25 lebih baik pada **48 kueri**.
- **Penggunaan Memori Puncak**: 85,17 MB Python RAM dan 367,15 MB GPU VRAM.
- Rincian hasil per kueri, tabel perbandingan 20 kueri sampel, uji signifikansi, analisis error, serta grafik tersimpan lengkap di folder `results/`.

## Struktur Direktori

```text
ir-scientific-search/
├── app.py                              # Antarmuka web pencarian (Streamlit)
├── README.md                           # Dokumentasi proyek & panduan reproduksi
├── requirements.txt                    # Daftar dependensi Python
├── notebooks/
│   └── Artikel Ilmiah.ipynb            # Notebook eksperimen Google Colab
├── results/
│   ├── evaluation_summary.csv          # Ringkasan metrik agregat 300 kueri
│   ├── per_query_all_300.csv           # Hasil evaluasi lengkap per kueri (300 kueri)
│   ├── sample_20_queries_comparison.csv# Tabel perbandingan 20 kueri sampel untuk laporan
│   ├── significance_test.json          # Hasil uji signifikansi Paired t-test
│   ├── memory_and_winloss.json         # Statistik Win/Tie/Loss & penggunaan memori puncak
│   ├── error_analysis.json             # 10 contoh analisis error (Stage 1 vs Stage 2)
│   ├── effectiveness_comparison.png    # Grafik perbandingan efektivitas metrik IR
│   └── latency_tradeoff.png            # Grafik trade-off latensi vs nDCG@10
├── scripts/
│   ├── download_corpus.py              # Skrip verifikasi & pengunduhan korpus BEIR SciFact
│   └── run_evaluation.py               # Skrip eksperimen evaluasi end-to-end (seed=42)
└── src/
    ├── __init__.py                     # Inisialisasi modul Python
    ├── data_loader.py                  # Loader dataset BEIR SciFact (Hugging Face)
    ├── preprocessing.py                # Praproses teks (lowercase, regex, NLTK stopwords)
    ├── bm25_retriever.py               # Stage 1: Lexical Retrieval (BM25Okapi)
    ├── reranker.py                     # Stage 2: Neural Re-Ranking (Cross-Encoder MiniLM)
    ├── pipeline.py                     # Integrasi MultiStageSearchEngine
    └── evaluator.py                    # Metrik nDCG@10, MAP@10, MRR@10, P@10, Paired t-test
```

## Cara Instalasi & Menjalankan Program

### 1. Instalasi Dependensi
Pastikan menggunakan Python 3.10+ lalu jalankan:
```bash
pip install -r requirements.txt
```

### 2. Unduh & Verifikasi Korpus BEIR SciFact
Korpus akan diunduh otomatis dari Hugging Face (`BeIR/scifact` dan `BeIR/scifact-qrels`) dan tersimpan di cache lokal:

**Linux / macOS / Google Colab:**
```bash
PYTHONPATH=. python scripts/download_corpus.py
```

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH="."; python scripts/download_corpus.py
```

### 3. Jalankan Evaluasi Lengkap (300 Kueri Uji)
> Disarankan dijalankan menggunakan GPU (misalnya NVIDIA T4 di Google Colab, durasi ~1,5 menit).

**Linux / macOS / Google Colab:**
```bash
PYTHONPATH=. python scripts/run_evaluation.py
```

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH="."; python scripts/run_evaluation.py
```

### 4. Jalankan Antarmuka Web Pencarian (Streamlit)
```bash
streamlit run app.py
```
Buka browser pada alamat `http://localhost:8501`.

## Reprodusibilitas, Lisensi Data & Etika
- **Reprodusibilitas**: Seluruh eksperimen menggunakan `RANDOM_SEED = 42` dengan dataset dan model pra-latih terbuka dari Hugging Face.
- **Sumber & Lisensi**: Dataset BEIR SciFact merujuk pada abstrak publikasi ilmiah terbuka dari NIH PubMed tanpa memuat data pribadi.
- **Batasan**: Sistem bersifat *extractive retrieval* untuk rujukan literatur ilmiah biomedis berbahasa Inggris dan bukan pengganti saran tenaga kesehatan profesional.
