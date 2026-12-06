from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET_NAME = "SetFit/ag_news"
SEED = 42
VALIDATION_SIZE = 0.10

VOCAB_SIZE = 20000
EMBEDDING_DIM = 100
MAX_LENGTH = 183

BATCH_SIZE = 128
EPOCHS = 10

WINDOW = 5
MIN_COUNT = 2
W2V_EPOCHS = 10

NUM_CLASSES = 4

LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = ROOT / "models"
FINAL_MODEL_PATH = MODELS_DIR / "final" / "best_model.keras"
CBOW_MODEL_PATH = MODELS_DIR / "cbow" / "word2vec_cbow.model"
SKIPGRAM_MODEL_PATH = MODELS_DIR / "skipgram" / "word2vec_skipgram.model"
ARTIFACTS_DIR = ROOT / "artifacts"
VOCABULARY_PATH = ARTIFACTS_DIR / "vocabulary" / "vectorizer.json"
REPORTS_DIR = ROOT / "reports"
WORD2VEC_COMPARISON_PATH = REPORTS_DIR / "word2vec" / "cbow_skipgram_comparison.json"