"""Checks for the untrusted mirror caption serialization."""
import pytest
from scripts.validate_rsicd import captions


def test_numpy_style_captions_preserve_text():
    assert captions("['one caption' \"It's another.\"]") == ["one caption", "It's another."]


def test_malformed_caption_array_is_rejected():
    with pytest.raises((ValueError, SyntaxError)):
        captions("[__import__('os')]")
