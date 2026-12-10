"""Tests for training both classifiers on a small slice of the real dataset."""
import numpy as np

from src.data import load_dataset
from src.features import build_tfidf, transform_tfidf
from src.models import build_keras_model, evaluate, predict_labels, train_baseline
from src.preprocessing import docs_from_lemmas, preprocess


def _tiny_data():
    data, _ = load_dataset(max_train=120, max_test=40)
    return data


def test_load_dataset_returns_real_splits():
    data = _tiny_data()
    assert len(data["texts_train"]) == 120
    assert len(data["texts_test"]) == 40
    assert len(data["labels"]) >= 2
    assert all(isinstance(t, str) and t.strip() for t in data["texts_train"])
    assert set(data["y_train"]) <= set(range(len(data["labels"])))


def test_baseline_trains_and_metrics_in_range():
    data = _tiny_data()
    lang = data["language"]
    docs_train = docs_from_lemmas(preprocess(data["texts_train"], language=lang))
    docs_test = docs_from_lemmas(preprocess(data["texts_test"], language=lang))
    _, X_train = build_tfidf(docs_train, max_features=1000)
    X_test = transform_tfidf(_, docs_test)
    clf = train_baseline(X_train, data["y_train"])
    metrics = evaluate(data["y_test"], clf.predict(X_test))
    for value in metrics.values():
        assert 0.0 <= value <= 1.0
    assert metrics["accuracy"] > 0.0


def test_keras_trains_and_predicts():
    data = _tiny_data()
    lang = data["language"]
    docs_train = docs_from_lemmas(preprocess(data["texts_train"], language=lang))
    docs_test = docs_from_lemmas(preprocess(data["texts_test"], language=lang))
    num_classes = len(data["labels"])
    model, vectorizer = build_keras_model(5000, num_classes, max_tokens=5000)
    vectorizer.adapt(docs_train)
    import tensorflow as tf

    history = model.fit(
        tf.constant([[t] for t in docs_train]),
        np.array(data["y_train"]),
        epochs=2, batch_size=32, verbose=0,
    )
    assert len(history.history["loss"]) == 2
    labels_pred, probs = predict_labels(model, docs_test)
    assert labels_pred.shape == (len(docs_test),)
    assert probs.shape == (len(docs_test), num_classes)
    assert set(labels_pred.tolist()) <= set(range(num_classes))
    metrics = evaluate(data["y_test"], labels_pred)
    for value in metrics.values():
        assert 0.0 <= value <= 1.0
