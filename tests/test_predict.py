"""Tests for model save/load and prediction on new text."""
import json
import os

import numpy as np
import tensorflow as tf

from src.models import build_keras_model, predict_labels
from src.predict import load_predictor, predict_texts

DOCS = [
    "me encanta este producto es buenisimo",
    "odio este servicio es pesimo",
    "el producto es bueno y barato",
    "que mal servicio nunca mas",
    "excelente atencion muy recomendable",
    "terrible experiencia no lo recomiendo",
    "me gusta mucho la calidad",
    "decepcion total muy malo",
]
LABELS = ["positivo", "negativo"]


def _train_tiny(tmp_path):
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    model, vectorizer = build_keras_model(500, 2, max_tokens=500)
    vectorizer.adapt(DOCS)
    model.fit(tf.constant([[t] for t in DOCS]), y, epochs=3, batch_size=4, verbose=0)
    model_path = os.path.join(tmp_path, "model.keras")
    labels_path = os.path.join(tmp_path, "labels.json")
    model.save(model_path)
    with open(labels_path, "w", encoding="utf-8") as fh:
        json.dump({"labels": LABELS}, fh)
    return model_path, labels_path


def test_save_and_load_roundtrip(tmp_path):
    model_path, labels_path = _train_tiny(str(tmp_path))
    assert os.path.exists(model_path)
    model, labels = load_predictor(model_path, labels_path)
    assert labels == LABELS
    out = predict_texts(["me encanta este producto"], model, labels)
    assert len(out) == 1
    assert out[0]["label"] in LABELS
    assert 0.0 <= out[0]["confidence"] <= 1.0
    assert abs(sum(out[0]["probabilities"].values()) - 1.0) < 1e-5


def test_predict_labels_valid_range(tmp_path):
    model_path, labels_path = _train_tiny(str(tmp_path))
    model, labels = load_predictor(model_path, labels_path)
    texts = ["me encanta", "que horrible", "todo bien"]
    preds, probs = predict_labels(model, texts)
    assert preds.shape == (3,)
    assert set(preds.tolist()) <= {0, 1}
    assert probs.shape == (3, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_predict_empty_string_does_not_crash(tmp_path):
    model_path, labels_path = _train_tiny(str(tmp_path))
    model, labels = load_predictor(model_path, labels_path)
    out = predict_texts([""], model, labels)
    assert out[0]["label"] in LABELS
