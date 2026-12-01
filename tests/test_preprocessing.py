import pytest

from src.preprocessing import normalize_text


def test_normalize_text_cleans_english_article_text():
    assert normalize_text("  Breaking NEWS: markets &amp; stocks!  ") == (
        "breaking news markets stocks"
    )


def test_normalize_text_is_idempotent():
    text = "Café &amp; NEWS!  Markets—Today"

    normalized = normalize_text(text)

    assert normalize_text(normalized) == normalized


def test_normalize_text_returns_empty_for_empty_or_whitespace_input():
    assert normalize_text("") == ""
    assert normalize_text(" \t\n ") == ""


def test_normalize_text_rejects_non_string_input():
    with pytest.raises(TypeError, match="text must be str"):
        normalize_text(None)

# ========= Test Session Starts ============
test_normalize_text_cleans_english_article_text()
test_normalize_text_is_idempotent()
test_normalize_text_returns_empty_for_empty_or_whitespace_input()
test_normalize_text_rejects_non_string_input()



# ========== Test Session Ends ==============


# TODO: Test sequence padding
# TODO: Test unknown words
# TODO: Test preprocessing consistency