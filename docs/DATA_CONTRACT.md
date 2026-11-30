# Shared Data Contract

Both developers must respect the same experimental protocol.

## Dataset

- Dataset: SetFit/ag_news
- Preserve the official test split.
- Split official training data into train and validation.
- Use stratification and random seed 42.
- Audit duplicates across splits.

## Preprocessing

- Use the same text normalization function.
- Fit the vocabulary on training data only.
- Train Word2Vec on training data only.
- Use the same integer encoding and padding.
- Save preprocessing artifacts for inference.

## Initial Configuration

- Vocabulary size: 20000
- Embedding dimension: 100
- Maximum sequence length: 128
- Number of classes: 4

Confirm parameters during EDA.

## Model Experiments

- M01: Keras SimpleRNN
- M02: Keras LSTM
- M03: CBOW SimpleRNN frozen
- M04: CBOW SimpleRNN fine-tuned
- M05: CBOW LSTM frozen
- M06: CBOW LSTM fine-tuned
- M07: Skip-Gram SimpleRNN frozen
- M08: Skip-Gram SimpleRNN fine-tuned
- M09: Skip-Gram LSTM frozen
- M10: Skip-Gram LSTM fine-tuned

## Evaluation

Select the final model using validation macro F1-score.
Evaluate all models on the same official test set.
Do not tune models using test results.