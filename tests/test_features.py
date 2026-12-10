"""Tests for TF-IDF and Keras vectorization."""
import numpy as np

from src.features import build_keras_vectorizer, build_tfidf, transform_tfidf

DOCS = [
    "producto bueno encanta",
    "servicio malo terrible",
    "producto regular normal",
    "encanta bueno producto",
    "malo servicio horrible",
    "normal regular producto",
]


def test_tfidf_fit_transform_shapes():
    vectorizer, X_train = build_tfidf(DOCS, max_features=50)
    assert X_train.shape[0] == len(DOCS)
    assert X_train.shape[1] <= 50
    X_new = transform_tfidf(vectorizer, ["producto bueno"])
    assert X_new.shape == (1, X_train.shape[1])


def test_tfidf_unseen_words_do_not_crash():
    vectorizer, _ = build_tfidf(DOCS, max_features=50)
    X_new = transform_tfidf(vectorizer, ["palabrainexistente zzz"])
    assert X_new.shape[0] == 1


def test_keras_vectorizer_adapt_and_output():
    vectorizer = build_keras_vectorizer(DOCS, max_tokens=100, output_length=8)
    import tensorflow as tf

    out = vectorizer(tf.constant(DOCS))
    assert out.shape == (len(DOCS), 8)
    assert out.numpy().max() < 100
    assert np.all(out.numpy() >= 0)
