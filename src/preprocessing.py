import re

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


# Owners: Developer 1 and Developer 2
# TODO: Regex cleaning
# TODO: Vocabulary construction
# TODO: Integer encoding
# TODO: OOV handling
# TODO: Sequence padding
# Fit vocabulary using training data only.