"""Train both classifiers, evaluate on the held-out test split, save the Keras
model and a metrics.json with the real measured numbers.

Usage:
    python -m src.train [--max-train 3000] [--max-test 1000] [--epochs 5]
                       [--out models] [--metrics metrics.json]
"""
import argparse
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from src.data import load_dataset
from src.features import build_tfidf, transform_tfidf
from src.models import build_keras_model, evaluate, predict_labels, train_baseline
from src.preprocessing import docs_from_lemmas, preprocess


def main():
    parser = argparse.ArgumentParser(description="Train text classifiers.")
    parser.add_argument("--max-train", type=int, default=3000)
    parser.add_argument("--max-test", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out", default="models")
    parser.add_argument("--metrics", default="metrics.json")
    args = parser.parse_args()

    t0 = time.time()
    data, used_fallback = load_dataset(max_train=args.max_train,
                                       max_test=args.max_test)
    lang = data["language"]
    print(f"Dataset: {data['dataset_name']} ({data['source']})")
    print(f"Fallback used: {used_fallback} | language: {lang}")
    print(f"Train: {len(data['texts_train'])} | Test: {len(data['texts_test'])} "
          f"| Classes: {data['labels']}")

    # --- Preprocessing (spaCy + NLTK) -------------------------------------
    lemmas_train = preprocess(data["texts_train"], language=lang)
    lemmas_test = preprocess(data["texts_test"], language=lang)
    docs_train = docs_from_lemmas(lemmas_train)
    docs_test = docs_from_lemmas(lemmas_test)

    # --- scikit-learn baseline (TF-IDF + LogisticRegression) ----------------
    tfidf, X_train = build_tfidf(docs_train)
    X_test = transform_tfidf(tfidf, docs_test)
    baseline = train_baseline(X_train, data["y_train"])
    baseline_metrics = evaluate(data["y_test"], baseline.predict(X_test))
    print("Baseline (TF-IDF + LogisticRegression):", baseline_metrics)

    # --- Keras neural classifier (end-to-end, raw text in) ------------------
    num_classes = len(data["labels"])
    model, vectorizer = build_keras_model(
        vocab_size=5000, num_classes=num_classes, max_tokens=5000)
    vectorizer.adapt(docs_train)
    y_train = np.array(data["y_train"])
    model.fit(
        tf.constant([[t] for t in docs_train]),
        y_train, epochs=args.epochs, batch_size=32, verbose=2,
        validation_split=0.1,
    )
    labels_pred, _ = predict_labels(model, docs_test)
    keras_metrics = evaluate(data["y_test"], labels_pred)
    print("Keras (Embedding + pooling + Dense):", keras_metrics)

    # --- Save artifacts ------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.out, "keras_model.keras")
    model.save(model_path)
    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as fh:
        json.dump({"labels": data["labels"]}, fh, ensure_ascii=False, indent=2)

    metrics = {
        "dataset": data["dataset_name"],
        "source": data["source"],
        "language": lang,
        "fallback_used": used_fallback,
        "n_train": len(data["texts_train"]),
        "n_test": len(data["texts_test"]),
        "labels": data["labels"],
        "epochs": args.epochs,
        "training_seconds": round(time.time() - t0, 1),
        "baseline_tfidf_logreg": baseline_metrics,
        "keras": keras_metrics,
    }
    with open(args.metrics, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)
    print(f"Saved model -> {model_path}")
    print(f"Saved metrics -> {args.metrics}")
    print(f"Total time: {time.time() - t0:.1f}s")
    return metrics


if __name__ == "__main__":
    main()
