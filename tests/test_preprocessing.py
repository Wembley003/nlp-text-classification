"""Tests for spaCy + NLTK preprocessing."""
import pytest

from src.preprocessing import (
    clean_text,
    docs_from_lemmas,
    get_nlp,
    lemmatize_spacy,
    preprocess,
    remove_stopwords,
    tokenize_nltk,
)


def test_clean_text_lowercases_and_drops_urls():
    out = clean_text("¡Me ENCANTA este producto! Mira https://ejemplo.com @usuario #tag")
    assert "https" not in out
    assert "ejemplo" not in out
    assert out == out.lower()
    assert "encanta" in out


def test_clean_text_empty():
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_tokenize_nltk_spanish():
    tokens = tokenize_nltk("me gusta mucho este producto")
    assert tokens == ["me", "gusta", "mucho", "este", "producto"]


def test_remove_stopwords_spanish():
    tokens = ["me", "gusta", "mucho", "este", "producto"]
    kept = remove_stopwords(tokens, language="spanish")
    assert "me" not in kept and "este" not in kept
    assert "gusta" in kept and "producto" in kept


def test_lemmatize_spacy_spanish():
    nlp = get_nlp("spanish")
    lemmas = lemmatize_spacy(["los productos son buenos"], nlp, "spanish")
    assert lemmas == [["producto", "bueno"]] or "producto" in lemmas[0]


def test_preprocess_pipeline_spanish():
    nlp = get_nlp("spanish")
    out = preprocess(["¡Me encantan los productos nuevos!"], language="spanish", nlp=nlp)
    assert isinstance(out, list) and len(out) == 1
    assert "encantar" in out[0] or "encanta" in out[0]
    assert "producto" in out[0]


def test_preprocess_empty_input():
    nlp = get_nlp("spanish")
    out = preprocess(["", "   "], language="spanish", nlp=nlp)
    assert out == [[], []]


def test_docs_from_lemmas():
    assert docs_from_lemmas([["me", "gusta"], ["producto", "bueno"]]) == [
        "me gusta",
        "producto bueno",
    ]


if __name__ == "__main__":
    pytest.main([__file__])
