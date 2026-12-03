# Owner: Developer 1
# TODO: Build SimpleRNN architecture
# TODO: Configure random embeddings
# TODO: Configure pretrained Word2Vec embeddings
# TODO: Support frozen and trainable embeddings

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Embedding, Input, LSTM

from src.config import EMBEDDING_DIM, MAX_LENGTH, NUM_CLASSES, VOCAB_SIZE


def build_lstm_model(
    vocab_size: int = VOCAB_SIZE,
    embedding_dim: int = EMBEDDING_DIM,
    max_length: int = MAX_LENGTH,
    lstm_units: int = 16,
    num_classes: int = NUM_CLASSES,
) -> Sequential:
    """Build and compile a simple Embedding + LSTM text classification model."""

    
    model = Sequential(
        [
            Input(shape=(max_length,), dtype="int32"),
            Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                embeddings_initializer="uniform",
            ),
            LSTM(lstm_units),
            Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
