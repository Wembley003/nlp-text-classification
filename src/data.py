"""Dataset loading.

Primary source: a small real Spanish sentiment dataset from Hugging Face.
Fallback (only if no Hugging Face dataset can be downloaded): sklearn's
``fetch_20newsgroups`` (English). The dataset actually used is always recorded
in the returned metadata and in the README — never silently swapped.
"""
from sklearn.datasets import fetch_20newsgroups

# (hub_id, config, text_column, label_column, split_train, split_test, language_filter)
# cardiffnlp/tweet_sentiment_multilingual has one config per language
# ("spanish" -> data/spanish/*.jsonl); columns: text, label
# (0=negative, 1=neutral, 2=positive).
SPANISH_CANDIDATES = [
    ("cardiffnlp/tweet_sentiment_multilingual", "spanish", "text", "label",
     "train", "test", None),
]


def _load_hf_candidate(spec):
    from datasets import load_dataset

    hub_id, config, text_col, label_col, split_train, split_test, lang = spec
    ds_train = load_dataset(hub_id, config, split=split_train)
    ds_test = load_dataset(hub_id, config, split=split_test)
    cols = ds_train.column_names
    if text_col not in cols or label_col not in cols:
        raise ValueError(f"{hub_id}: missing columns {text_col!r}/{label_col!r} (has {cols})")
    train = ds_train
    test = ds_test
    if lang and "language" in cols:
        train = train.filter(lambda ex: ex["language"] == lang)
        test = test.filter(lambda ex: ex["language"] == lang)
    label_names = None
    try:
        feats = ds_train.features[label_col]
        label_names = list(feats.names) if hasattr(feats, "names") else None
    except Exception:
        label_names = None
    return {
        "texts_train": list(train[text_col]),
        "y_train": list(train[label_col]),
        "texts_test": list(test[text_col]),
        "y_test": list(test[label_col]),
        "labels": label_names,
        "dataset_name": hub_id,
        "source": f"https://huggingface.co/datasets/{hub_id}",
        "language": "spanish",
    }


def _load_raw_jsonl(spec, local_dir="data/hf"):
    """Fallback for script-based Hub datasets: download the raw JSONL files
    from the dataset repo and parse them (same real data, no loading script)."""
    import json

    from huggingface_hub import hf_hub_download

    hub_id, config, text_col, label_col, split_train, split_test, lang = spec

    def _read(split):
        path = hf_hub_download(
            repo_id=hub_id, filename=f"data/{config}/{split}.jsonl",
            repo_type="dataset", local_dir=local_dir,
        )
        texts, ys = [], []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                texts.append(row[text_col])
                ys.append(int(row[label_col]))
        return texts, ys

    texts_train, y_train = _read(split_train)
    texts_test, y_test = _read(split_test)
    return {
        "texts_train": texts_train,
        "y_train": y_train,
        "texts_test": texts_test,
        "y_test": y_test,
        # Label names from the dataset card (0=negative, 1=neutral, 2=positive).
        "labels": ["negative", "neutral", "positive"],
        "dataset_name": hub_id,
        "source": f"https://huggingface.co/datasets/{hub_id}",
        "language": "spanish",
    }


def load_spanish_sentiment():
    """Try each Hugging Face Spanish candidate; return the first that loads."""
    errors = []
    for spec in SPANISH_CANDIDATES:
        try:
            return _load_hf_candidate(spec)
        except Exception as exc:  # noqa: BLE001 - try next loader, report all errors
            errors.append(f"{spec[0]} (datasets lib): {exc}")
        try:
            return _load_raw_jsonl(spec)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{spec[0]} (raw JSONL): {exc}")
    raise RuntimeError("No Spanish Hugging Face dataset could be loaded:\n" + "\n".join(errors))


def load_fallback_20newsgroups(categories=None, max_train=None, max_test=None, seed=42):
    """English fallback: 4-topic subset of 20 Newsgroups (real sklearn dataset)."""
    if categories is None:
        categories = ["sci.space", "rec.sport.baseball", "comp.graphics",
                      "talk.politics.misc"]
    train = fetch_20newsgroups(subset="train", categories=categories,
                               remove=("headers", "footers", "quotes"),
                               shuffle=True, random_state=seed)
    test = fetch_20newsgroups(subset="test", categories=categories,
                              remove=("headers", "footers", "quotes"),
                              shuffle=True, random_state=seed)
    texts_train, y_train = list(train.data), list(train.target)
    texts_test, y_test = list(test.data), list(test.target)
    if max_train:
        texts_train, y_train = texts_train[:max_train], y_train[:max_train]
    if max_test:
        texts_test, y_test = texts_test[:max_test], y_test[:max_test]
    return {
        "texts_train": texts_train,
        "y_train": y_train,
        "texts_test": texts_test,
        "y_test": y_test,
        "labels": list(train.target_names),
        "dataset_name": "sklearn:fetch_20newsgroups (4 categories)",
        "source": "https://scikit-learn.org/stable/datasets/real_world.html#newsgroups",
        "language": "english",
    }


def load_dataset(max_train=None, max_test=None, seed=42):
    """Load Spanish sentiment from Hugging Face, else the 20 Newsgroups fallback.

    Returns (data_dict, used_fallback: bool). Applies the size caps after loading.
    """
    try:
        data = load_spanish_sentiment()
        used_fallback = False
    except Exception:
        data = load_fallback_20newsgroups(seed=seed)
        used_fallback = True
    if max_train:
        data["texts_train"] = data["texts_train"][:max_train]
        data["y_train"] = data["y_train"][:max_train]
    if max_test:
        data["texts_test"] = data["texts_test"][:max_test]
        data["y_test"] = data["y_test"][:max_test]
    if data["labels"] is None:
        uniq = sorted(set(data["y_train"]) | set(data["y_test"]))
        data["labels"] = [str(u) for u in uniq]
    return data, used_fallback
