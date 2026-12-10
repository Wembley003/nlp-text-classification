"""Feature extraction: TF-IDF (scikit-learn baseline) and Keras text vectorization."""
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(docs_train, max_features=5000):
    """Fit a TF-IDF vectorizer on preprocessed documents (space-joined lemmas)."""
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(docs_train)
    return vectorizer, X_train


def transform_tfidf(vectorizer, docs):
    return vectorizer.transform(docs)


def build_keras_vectorizer(docs_train, max_tokens=5000, output_length=64):
    """Keras TextVectorization layer adapted on the training documents."""
    import tensorflow as tf

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode="int",
        output_sequence_length=output_length,
    )
    vectorizer.adapt(docs_train)
    return vectorizer
