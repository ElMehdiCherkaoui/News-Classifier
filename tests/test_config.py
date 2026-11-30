from src.config import NUM_CLASSES, LABELS


def test_number_of_classes():
    assert NUM_CLASSES == 4
    assert len(LABELS) == NUM_CLASSES


def test_label_mapping():
    assert LABELS[0] == "World"
    assert LABELS[1] == "Sports"
    assert LABELS[2] == "Business"
    assert LABELS[3] == "Sci/Tech"