# Owner: Developer 1

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from tensorflow.keras.models import Model, load_model

from src.config import FINAL_MODEL_PATH, LABELS, MODELS_DIR, VOCABULARY_PATH
from src.preprocessing import normalize_text


def save_inference_artifacts(
    model: Model,
    vocabulary: Sequence[str],
    max_length: int,
    model_path: str | Path = FINAL_MODEL_PATH,
    vectorizer_path: str | Path = VOCABULARY_PATH,
) -> tuple[Path, Path]:
    """Save the trained Keras model and preprocessing vocabulary for inference."""
    
    if not vocabulary:
        raise ValueError("vocabulary must not be empty.")
    if max_length < 1:
        raise ValueError("max_length must be a positive integer.")

    saved_model_path = Path(model_path)
    saved_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(saved_model_path)

    saved_vectorizer_path = Path(vectorizer_path)
    saved_vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vocabulary": list(vocabulary),
        "max_length": int(max_length),
    }
    saved_vectorizer_path.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return saved_model_path, saved_vectorizer_path


def find_saved_model(model_path: str | Path | None = None) -> Path:
    """Locate the saved Keras model file or raise FileNotFoundError."""
    if model_path is not None:
        candidate = Path(model_path)
        if not candidate.is_file():
            raise FileNotFoundError(f"Saved model not found: {candidate}")
        return candidate

    if FINAL_MODEL_PATH.is_file():
        return FINAL_MODEL_PATH

    for search_dir in (MODELS_DIR / "final", MODELS_DIR / "keras"):
        for pattern in ("*.keras", "*.h5"):
            matches = sorted(search_dir.glob(pattern))
            if matches:
                return matches[0]

    raise FileNotFoundError(
        f"No saved Keras model found. Expected one at {FINAL_MODEL_PATH}."
    )


def load_saved_model(model_path: str | Path | None = None) -> Model:
    """Load a saved Keras classification model from disk."""
    resolved_path = find_saved_model(model_path)
    return load_model(resolved_path, compile=False)


def load_preprocessing_artifacts(
    vectorizer_path: str | Path = VOCABULARY_PATH,
) -> tuple[list[str], int]:
    """Load the saved vocabulary list and sequence max_length."""
    path = Path(vectorizer_path)
    if not path.is_file() and path == VOCABULARY_PATH:
        alternate_path = path.with_name("ag_news_vectorizer.json")
        if alternate_path.is_file():
            path = alternate_path
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing artifacts not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    vocabulary = data.get("vocabulary")
    max_length = data.get("max_length")

    if max_length is None:
        max_length = data.get("config", {}).get("output_sequence_length")

    if not isinstance(vocabulary, list) or not vocabulary or not all(
        isinstance(token, str) for token in vocabulary
    ):
        raise ValueError("Invalid vocabulary in preprocessing artifacts.")
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length < 1:
        raise ValueError("Invalid max_length in preprocessing artifacts.")

    return vocabulary, max_length


def preprocess_article(
    text: str,
    vocabulary: Sequence[str],
    max_length: int,
) -> dict:
    """Normalize, tokenize, integer-encode, and pad a single news article."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not vocabulary:
        raise ValueError("vocabulary must not be empty.")
    if max_length < 1:
        raise ValueError("max_length must be a positive integer.")

    cleaned_text = normalize_text(text)
    if not cleaned_text:
        raise ValueError("Please provide a non-empty news article.")

    tokens = cleaned_text.split()
    word_to_index = {word: idx for idx, word in enumerate(vocabulary)}
    unk_id = word_to_index.get("[UNK]", 1)

    token_ids = [word_to_index.get(token, unk_id) for token in tokens]
    truncated_ids = token_ids[:max_length]

    padded_sequence = np.zeros((1, max_length), dtype="int32")
    padded_sequence[0, : len(truncated_ids)] = truncated_ids

    return {
        "cleaned_text": cleaned_text,
        "tokens": tokens,
        "token_ids": token_ids,
        "padded_sequence": padded_sequence,
    }


def predict_article(
    text: str,
    model: Model,
    vocabulary: Sequence[str],
    max_length: int,
    labels: Mapping[int, str] = LABELS,
) -> dict:
    """Preprocess an article and return the predicted category and probabilities."""
    preprocessed = preprocess_article(text, vocabulary, max_length)
    raw_probabilities = np.asarray(
        model.predict(preprocessed["padded_sequence"], verbose=0),
        dtype="float64",
    )
    if raw_probabilities.ndim != 2 or raw_probabilities.shape[0] != 1:
        raise ValueError(
            f"Expected prediction shape (1, {len(labels)}), got {raw_probabilities.shape}."
        )

    probabilities = raw_probabilities[0]
    if probabilities.shape[0] != len(labels):
        raise ValueError(
            f"Expected {len(labels)} class probabilities, got {probabilities.shape[0]}."
        )

    predicted_index = int(np.argmax(probabilities))
    predicted_label = labels[predicted_index]
    confidence = float(probabilities[predicted_index])
    probability_by_label = {
        labels[idx]: float(probabilities[idx])
        for idx in sorted(labels)
    }

    return {
        **preprocessed,
        "predicted_index": predicted_index,
        "predicted_label": predicted_label,
        "confidence": confidence,
        "probabilities": probability_by_label,
    }
