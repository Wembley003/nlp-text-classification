"""Text preprocessing with spaCy (lemmatization) and NLTK (tokenization, stopwords)."""
import os
import re

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"[@#]\w+")
NON_WORD_RE = re.compile(r"[^a-záéíóúñü0-9\s]", re.IGNORECASE)
SPACE_RE = re.compile(r"\s+")

_nlp_cache = {}
_stopwords_cache = {}


def ensure_nltk_data():
    """Download the small NLTK resources this module needs (idempotent)."""
    for resource in ("punkt", "punkt_tab", "stopwords"):
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource
                           else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def clean_text(text: str) -> str:
    """Lowercase, drop URLs/mentions, keep letters (incl. Spanish accents) and digits."""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def tokenize_nltk(text: str, language: str = "spanish") -> list:
    """Tokenize with NLTK. ``text`` should already be cleaned."""
    ensure_nltk_data()
    return word_tokenize(text, language=language)


def spanish_stopwords() -> set:
    if "spanish" not in _stopwords_cache:
        ensure_nltk_data()
        _stopwords_cache["spanish"] = set(stopwords.words("spanish"))
    return _stopwords_cache["spanish"]


def english_stopwords() -> set:
    if "english" not in _stopwords_cache:
        ensure_nltk_data()
        _stopwords_cache["english"] = set(stopwords.words("english"))
    return _stopwords_cache["english"]


def get_stopwords(language: str) -> set:
    return spanish_stopwords() if language == "spanish" else english_stopwords()


def remove_stopwords(tokens: list, language: str = "spanish") -> list:
    stop = get_stopwords(language)
    return [t for t in tokens if t not in stop]


def get_nlp(language: str = "spanish"):
    """Load (and cache) the spaCy pipeline. Raises a clear error if the model is missing."""
    import spacy

    model = "es_core_news_sm" if language == "spanish" else "en_core_web_sm"
    if model not in _nlp_cache:
        try:
            _nlp_cache[model] = spacy.load(model)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model '{model}' is not installed. Run: "
                f"python -m spacy download {model}"
            ) from exc
    return _nlp_cache[model]


def lemmatize_spacy(texts, nlp, language: str = "spanish"):
    """Lemmatize a batch of cleaned texts with spaCy. Returns a list of lemma lists."""
    stop = get_stopwords(language)
    out = []
    for doc in nlp.pipe(texts, batch_size=64):
        lemmas = [
            tok.lemma_.lower()
            for tok in doc
            if tok.is_alpha and tok.lemma_.lower() not in stop and len(tok.lemma_) > 1
        ]
        out.append(lemmas)
    return out


def preprocess(texts, language: str = "spanish", nlp=None):
    """Full pipeline: clean -> NLTK tokenize -> stopword removal -> spaCy lemmatize.

    Returns a list of lemma lists, one per input text. Empty/invalid inputs yield [].
    """
    if isinstance(texts, str):
        texts = [texts]
    cleaned = [clean_text(t or "") for t in texts]
    # NLTK tokenization + stopword filtering (keeps the pipeline honest about
    # which library does what), then spaCy lemmatization on the joined tokens.
    tokenized = [
        " ".join(remove_stopwords(tokenize_nltk(c, language), language)) if c else ""
        for c in cleaned
    ]
    if nlp is None:
        nlp = get_nlp(language)
    return lemmatize_spacy(tokenized, nlp, language)


def docs_from_lemmas(lemmas_list) -> list:
    """Join lemma lists into space-separated documents (for TF-IDF / vectorizers)."""
    return [" ".join(lemmas) for lemmas in lemmas_list]
