import re
import nltk
from nltk.corpus import stopwords

try:
    STOPWORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOPWORDS = set(stopwords.words("english"))

def preprocess_text(text: str, remove_stopwords: bool = True) -> list[str]:
    """
    Pipeline praproses teks untuk baseline leksikal (BM25):
    1. Case folding (lowercase)
    2. Penghapusan tanda baca & karakter non-alfanumerik
    3. Tokenisasi berbasis spasi
    4. Penghapusan stopword bahasa Inggris
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return tokens
