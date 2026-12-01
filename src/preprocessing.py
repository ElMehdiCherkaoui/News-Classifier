import html
import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize text consistently for training and inference"""

    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")

    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Owners: Developer 1 and Developer 2
# TODO: Regex cleaning
# TODO: Vocabulary construction
# TODO: Integer encoding
# TODO: OOV handling
# TODO: Sequence padding
# Fit vocabulary using training data only.