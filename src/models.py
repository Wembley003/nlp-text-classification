"""Classifiers: a scikit-learn TF-IDF + LogisticRegression baseline and a
TensorFlow/Keras neural classifier (embedding + pooling + dense)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def train_baseline(X_train, y_train):
    # alpha=1.0 == C=1.0 (sklearn >= 1.10 deprecates C in LogisticRegression).
    clf = LogisticRegression(max_iter=1000, alpha=1.0)
    clf.fit(X_train, y_train)
    return clf


def build_keras_model(vocab_size, num_classes, embedding_dim=32, max_tokens=5000,
                      output_length=64):
    """End-to-end model: raw string in, class probabilities out.

    TextVectorization is the first layer, so the saved model accepts raw text.
    """
    import tensorflow as tf

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=output_length,
    )
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,), dtype=tf.string),
        vectorizer,
        tf.keras.layers.Embedding(input_dim=max_tokens, output_dim=embedding_dim,
                                  mask_zero=True),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, vectorizer


def evaluate(y_true, y_pred):
    """Macro-averaged classification metrics (measured, never invented)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro",
                                                 zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro",
                                           zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def predict_labels(model, texts):
    """Predict class indices for raw texts with a saved/loaded Keras model."""
    import tensorflow as tf

    x = tf.constant([[t] for t in texts])
    probs = model.predict(x, verbose=0)
    labels = np.argmax(probs, axis=1)
    return labels, probs
