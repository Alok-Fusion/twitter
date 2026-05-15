"""Feature extraction utilities for tweet optimization."""

from __future__ import annotations

import re
from typing import Dict

import emoji


QUESTION_WORDS = ("why", "how", "what", "would", "can", "do", "is")
POWER_WORDS = ("stop", "never", "always", "you", "this", "new", "just")
EMOTIONAL_KEYWORDS = (
    "love",
    "hate",
    "amazing",
    "terrible",
    "wow",
    "omg",
    "incredible",
)
CALL_TO_ACTIONS = ("link", "comment", "share", "follow", "retweet", "rt")


def _clip_score(value: float) -> float:
    """Clip a score into the expected normalized range."""

    return max(0.0, min(1.0, value))


def extract_features(tweet: str) -> Dict[str, float]:
    """Extract normalized feature scores from a tweet draft.

    The feature set balances curiosity, readability, emotional framing,
    hashtag discipline, and overall structure.
    """

    text = (tweet or "").strip()
    lower_text = text.lower()

    hook_strength = 0.0
    if re.match(rf"^({'|'.join(QUESTION_WORDS)})\b", lower_text):
        hook_strength += 1.0
    if re.search(r"\d", text):
        hook_strength += 0.3
    if re.match(rf"^({'|'.join(POWER_WORDS)})\b", lower_text):
        hook_strength += 0.3
    hook_strength = _clip_score(hook_strength)

    character_count = len(text)
    if 80 <= character_count <= 180:
        clarity = 1.0
    elif 60 <= character_count <= 240:
        clarity = 0.75
    elif 40 <= character_count <= 260:
        clarity = 0.5
    else:
        clarity = 0.2

    emoji_count = len(emoji.emoji_list(text))
    exclamation_count = text.count("!")
    emotional_keyword_count = len(
        re.findall(rf"\b({'|'.join(EMOTIONAL_KEYWORDS)})\b", lower_text)
    )
    emotional_pull = _clip_score(
        (emoji_count + exclamation_count + emotional_keyword_count) / 5.0
    )

    hashtag_count = len(re.findall(r"#\w+", text))
    if hashtag_count == 0:
        hashtag_score = 0.60
    elif 1 <= hashtag_count <= 2:
        hashtag_score = 0.95
    elif 3 <= hashtag_count <= 4:
        hashtag_score = 0.70
    else:
        hashtag_score = 0.30

    words = re.findall(r"\b[\w']+\b", text)
    average_word_length = (
        sum(len(word) for word in words) / len(words) if words else 0.0
    )
    if 3 <= average_word_length <= 5:
        readability = 1.0
    elif 2 <= average_word_length <= 6:
        readability = 0.75
    else:
        readability = 0.5

    if any(len(word) > 15 for word in words):
        readability -= 0.15
    if re.search(rf"\b({'|'.join(CALL_TO_ACTIONS)})\b", lower_text):
        readability += 0.10
    readability = _clip_score(readability)

    return {
        "hook_strength": hook_strength,
        "clarity": clarity,
        "emotional_pull": emotional_pull,
        "hashtag_score": hashtag_score,
        "readability": readability,
    }
