"""Predict with a saved Keras model (accepts raw text).

Usage:
    python -m src.predict "Me encanta este producto" "Qué mal servicio"
    python -m src.predict --model models/keras_model.keras --labels models/labels.json
"""
import argparse
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def load_predictor(model_path="models/keras_model.keras",
                   labels_path="models/labels.json"):
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path)
    with open(labels_path, encoding="utf-8") as fh:
        labels = json.load(fh)["labels"]
    return model, labels


def predict_texts(texts, model, labels):
    import tensorflow as tf

    x = tf.constant([[t] for t in texts])
    probs = model.predict(x, verbose=0)
    out = []
    for text, prob in zip(texts, probs):
        idx = int(prob.argmax())
        out.append({
            "text": text,
            "label": labels[idx],
            "confidence": float(prob[idx]),
            "probabilities": {labels[i]: float(p) for i, p in enumerate(prob)},
        })
    return out


def main():
    parser = argparse.ArgumentParser(description="Classify raw texts.")
    parser.add_argument("texts", nargs="+", help="Texts to classify")
    parser.add_argument("--model", default="models/keras_model.keras")
    parser.add_argument("--labels", default="models/labels.json")
    args = parser.parse_args()
    model, labels = load_predictor(args.model, args.labels)
    for item in predict_texts(args.texts, model, labels):
        print(f"{item['label']} ({item['confidence']:.2f}) :: {item['text']}")


if __name__ == "__main__":
    main()
