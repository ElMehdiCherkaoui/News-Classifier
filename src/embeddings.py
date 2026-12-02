from collections.abc import Iterable, Sequence
from pathlib import Path

from gensim.models import Word2Vec

from src.config import CBOW_MODEL_PATH, EMBEDDING_DIM, MIN_COUNT, SEED, W2V_EPOCHS, WINDOW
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
) -> Word2Vec:
    """Train and save a deterministic CBOW Word2Vec model."""


    sentences = [list(sentence) for sentence in corpus]

    if not sentences or any(not sentence for sentence in sentences):
        raise ValueError("The training corpus must contain non-empty tokenized sentences.")
    
    if any(not isinstance(token, str) or not token for sentence in sentences for token in sentence):
        raise ValueError("Every corpus token must be a non-empty string.")

    model = Word2Vec(
        vector_size=EMBEDDING_DIM,
        window=WINDOW,
        min_count=MIN_COUNT,
        workers=1,
        sg=0,
        seed=SEED,
    )

    model.build_vocab(sentences)

    if not model.wv.key_to_index:
        raise ValueError(
            f"No tokens meet min_count={MIN_COUNT}; provide a larger training corpus."
        )
    
    model.train(sentences, total_examples=model.corpus_count, epochs=W2V_EPOCHS)

    model_path = Path(save_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    return model

# =========== End Train Word2Vec CBOW =============



# Owner: Developer 2
# TODO: Train Word2Vec Skip-Gram
# TODO: Create embedding matrices
# TODO: Align matrices with the shared Keras vocabulary