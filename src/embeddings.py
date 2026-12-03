import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

from src.config import (
    CBOW_MODEL_PATH,
    EMBEDDING_DIM,
    MIN_COUNT,
    SEED,
    SKIPGRAM_MODEL_PATH,
    W2V_EPOCHS,
    WINDOW,
    WORD2VEC_COMPARISON_PATH,
)
from src.preprocessing import normalize_text


# =========== Start Train Word2Vec CBOW =============

def prepare_training_corpus(texts: Iterable[str]) -> list[list[str]]:
    """Normalize training texts and return non-empty tokenized sentences."""

    corpus = [
        tokens
        for text in texts
        if (tokens := normalize_text(text).split())
    ]
    if not corpus:
        raise ValueError("The training corpus contains no non-empty normalized texts.")
    return corpus


def train_cbow_model(
    corpus: Iterable[Sequence[str]],
    save_path: str | Path = CBOW_MODEL_PATH,
    vector_size: int = EMBEDDING_DIM,
    window: int = WINDOW,
    min_count: int = MIN_COUNT,
    epochs: int = W2V_EPOCHS,
) -> Word2Vec:
    """Train and save a deterministic CBOW Word2Vec model."""
    return _train_word2vec_model(
        corpus,
        sg=0,
        save_path=save_path,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
    )


def train_skipgram_model(
    corpus: Iterable[Sequence[str]],
    save_path: str | Path = SKIPGRAM_MODEL_PATH,
    vector_size: int = EMBEDDING_DIM,
    window: int = WINDOW,
    min_count: int = MIN_COUNT,
    epochs: int = W2V_EPOCHS,
) -> Word2Vec:
    """Train and save Skip-Gram using the shared Word2Vec configuration."""
    return _train_word2vec_model(
        corpus,
        sg=1,
        save_path=save_path,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
    )


def _train_word2vec_model(
    corpus: Iterable[Sequence[str]],
    sg: int,
    save_path: str | Path,
    vector_size: int = EMBEDDING_DIM,
    window: int = WINDOW,
    min_count: int = MIN_COUNT,
    epochs: int = W2V_EPOCHS,
) -> Word2Vec:
    sentences = [list(sentence) for sentence in corpus]
    if not sentences or any(not sentence for sentence in sentences):
        raise ValueError("The training corpus must contain non-empty tokenized sentences.")
    if any(not isinstance(token, str) or not token for sentence in sentences for token in sentence):
        raise ValueError("Every corpus token must be a non-empty string.")

    model = Word2Vec(
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=1,
        sg=sg,
        seed=SEED,
    )
    model.build_vocab(sentences)
    if not model.wv.key_to_index:
        raise ValueError(
            f"No tokens meet min_count={min_count}; provide a larger training corpus."
        )
    model.train(sentences, total_examples=model.corpus_count, epochs=epochs)
    model_path = Path(save_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    return model


def compare_word2vec_models(
    cbow_model: Word2Vec,
    skipgram_model: Word2Vec,
    probe_words: Sequence[str],
    cbow_training_seconds: float | None,
    skipgram_training_seconds: float,
    save_path: str | Path = WORD2VEC_COMPARISON_PATH,
    topn: int = 10,
) -> dict:
    """Compare nearest-neighbor lists and save reproducible lexical measures."""
    if topn < 1:
        raise ValueError("topn must be a positive integer.")
    if cbow_model.sg != 0 or skipgram_model.sg != 1:
        raise ValueError("Expected a CBOW model (sg=0) and a Skip-Gram model (sg=1).")
    shared_parameters = ("vector_size", "window", "min_count", "epochs")
    mismatched_parameters = [
        parameter
        for parameter in shared_parameters
        if getattr(cbow_model, parameter) != getattr(skipgram_model, parameter)
    ]
    if mismatched_parameters:
        raise ValueError(
            f"CBOW and Skip-Gram parameters differ: {mismatched_parameters}"
        )
    if (
        cbow_model.corpus_count != skipgram_model.corpus_count
        or cbow_model.corpus_total_words != skipgram_model.corpus_total_words
    ):
        raise ValueError("CBOW and Skip-Gram were not trained on corpora of the same size.")

    cbow_vocabulary = set(cbow_model.wv.key_to_index)
    skipgram_vocabulary = set(skipgram_model.wv.key_to_index)
    shared_vocabulary = cbow_vocabulary & skipgram_vocabulary
    vocabulary_union = cbow_vocabulary | skipgram_vocabulary

    probe_results = {}
    for word in probe_words:
        if word not in shared_vocabulary:
            continue
        cbow_neighbors = cbow_model.wv.most_similar(word, topn=topn)
        skipgram_neighbors = skipgram_model.wv.most_similar(word, topn=topn)
        cbow_neighbor_words = [neighbor for neighbor, _ in cbow_neighbors]
        skipgram_neighbor_words = [neighbor for neighbor, _ in skipgram_neighbors]
        common_neighbors = set(cbow_neighbor_words) & set(skipgram_neighbor_words)
        neighbor_union = set(cbow_neighbor_words) | set(skipgram_neighbor_words)
        probe_results[word] = {
            "cbow_neighbors": [
                {"word": neighbor, "similarity": float(score)}
                for neighbor, score in cbow_neighbors
            ],
            "skipgram_neighbors": [
                {"word": neighbor, "similarity": float(score)}
                for neighbor, score in skipgram_neighbors
            ],
            "neighbor_overlap_count": len(common_neighbors),
            "neighbor_jaccard_at_k": (
                len(common_neighbors) / len(neighbor_union) if neighbor_union else 0.0
            ),
        }

    if not probe_results:
        raise ValueError("No requested probe words are present in both model vocabularies.")

    comparison = {
        "parameters": {
            "vector_size": cbow_model.vector_size,
            "window": WINDOW,
            "min_count": MIN_COUNT,
            "epochs": W2V_EPOCHS,
            "cbow_sg": cbow_model.sg,
            "skipgram_sg": skipgram_model.sg,
            "workers": 1,
        },
        "training": {
            "corpus_documents": cbow_model.corpus_count,
            "corpus_tokens": cbow_model.corpus_total_words,
            "cbow_seconds": (
                None if cbow_training_seconds is None else float(cbow_training_seconds)
            ),
            "skipgram_seconds": float(skipgram_training_seconds),
        },
        "vocabulary": {
            "cbow_size": len(cbow_vocabulary),
            "skipgram_size": len(skipgram_vocabulary),
            "shared_size": len(shared_vocabulary),
            "jaccard": len(shared_vocabulary) / len(vocabulary_union),
        },
        "probes": probe_results,
    }

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(comparison, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return comparison


def build_embedding_matrix(
    vocabulary: Sequence[str],
    word2vec_model: Word2Vec,
    embedding_dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Build an embedding matrix aligned with the Keras vocabulary."""
    if not vocabulary:
        raise ValueError("vocabulary must not be empty.")
    if word2vec_model.vector_size != embedding_dim:
        raise ValueError(
            f"Expected Word2Vec vector_size={embedding_dim}, got {word2vec_model.vector_size}."
        )

    embedding_matrix = np.zeros((len(vocabulary), embedding_dim), dtype="float32")
    for index, word in enumerate(vocabulary):
        if word in ("", "[UNK]"):
            continue
        if word in word2vec_model.wv:
            embedding_matrix[index] = word2vec_model.wv[word]
    return embedding_matrix