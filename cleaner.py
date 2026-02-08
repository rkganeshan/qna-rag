import re
from typing import List


def clean_text(raw_text: str) -> str:
    """
    Step 2 of RAG:
    Clean raw extracted text to improve signal quality.

    Goal:
    - Reduce navigation/footer noise
    - Keep semantic content
    - Preserve reading order
    """

    # Common junk phrases found in docs / product sites
    junk_phrases = [
        "skip to content",
        "sign in",
        "sign up",
        "log in",
        "contact support",
        "cookie",
        "privacy policy",
        "terms of service",
        "all rights reserved",
        "©",
    ]

    text = raw_text.lower()

    # Remove junk phrases
    for phrase in junk_phrases:
        text = text.replace(phrase, " ")

    # Remove excessive punctuation
    text = re.sub(r"[•·●]", " ", text)

    # Normalize whitespace again (important!)
    text = re.sub(r"\s+", " ", text).strip()

    return text
