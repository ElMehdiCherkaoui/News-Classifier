# Owner: Developer 1

import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.initializers import Constant
from tensorflow.keras.layers import Dense, Embedding, Input, LSTM, SimpleRNN

from src.config import EMBEDDING_DIM, MAX_LENGTH, NUM_CLASSES, VOCAB_SIZE


def _build_recurrent_model(
    recurrent_layer: SimpleRNN | LSTM,
    vocab_size: int,
    embedding_dim: int,
    max_length: int,
    num_classes: int,
    embedding_matrix: np.ndarray | None = None,
    trainable: bool = True,
) -> Sequential:
    """Build and compile a sequential text classifier with random or pretrained embeddings."""
    
    if embedding_matrix is not None:
        matrix = np.asarray(embedding_matrix, dtype="float32")
        if matrix.shape != (vocab_size, embedding_dim):
            raise ValueError(
                f"Expected embedding_matrix shape {(vocab_size, embedding_dim)}, got {matrix.shape}."
            )
        initializer = Constant(matrix)
    else:
        initializer = "uniform"

    model = Sequential(
        [
            Input(shape=(max_length,), dtype="int32"),
            Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                embeddings_initializer=initializer,
                trainable=trainable,
            ),
            recurrent_layer,
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_simplernn_model(
    vocab_size: int = VOCAB_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
    max_length: int = MAX_LENGTH,
    rnn_units: int = 16,
    num_classes: int = NUM_CLASSES,
    embedding_matrix: np.ndarray | None = None,
    trainable: bool = True,
) -> Sequential:
    """Build and compile a SimpleRNN text classification model."""

    return _build_recurrent_model(
        recurrent_layer=SimpleRNN(rnn_units),
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
        num_classes=num_classes,
        embedding_matrix=embedding_matrix,
        trainable=trainable,
    )


def build_lstm_model(
    vocab_size: int = VOCAB_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
    max_length: int = MAX_LENGTH,
    lstm_units: int = 16,
    num_classes: int = NUM_CLASSES,
    embedding_matrix: np.ndarray | None = None,
    trainable: bool = True,
) -> Sequential:
    """Build and compile a simple Embedding + LSTM text classification model."""

    return _build_recurrent_model(
        recurrent_layer=LSTM(lstm_units),
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        max_length=max_length,
        num_classes=num_classes,
        embedding_matrix=embedding_matrix,
        trainable=trainable,
    )
