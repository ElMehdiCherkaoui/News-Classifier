from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Dataset
DATASET_NAME = "SetFit/ag_news"
SEED = 42
VALIDATION_SIZE = 0.10

# NLP parameters
VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
MAX_LENGTH = 128

# Training parameters
BATCH_SIZE = 128
EPOCHS = 10

# Word2Vec parameters
WINDOW = 5
MIN_COUNT = 2
W2V_EPOCHS = 10

# Classes
NUM_CLASSES = 4

LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

# Paths
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT / "models"
CBOW_MODEL_PATH = MODELS_DIR / "cbow" / "word2vec_cbow.model"
SKIPGRAM_MODEL_PATH = MODELS_DIR / "skipgram" / "word2vec_skipgram.model"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
WORD2VEC_COMPARISON_PATH = REPORTS_DIR / "word2vec" / "cbow_skipgram_comparison.json"