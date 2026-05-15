"""BERT-backed training, generation, and refinement helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import re
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from scorer import extract_features

BERT_BASE_MODEL = os.getenv(
    "TWEET_OPTIMIZER_BERT_BASE_MODEL",
    "google/bert_uncased_L-2_H-128_A-2",
)
BERT_MODEL_SUBDIR = os.path.join("artifacts", "bert_sentiment")
BERT_METADATA_FILENAME = "metadata.json"
MAX_TOKEN_LENGTH = 96
DEFAULT_MAX_TRAIN_SAMPLES = 6_000
DEFAULT_EPOCHS = 1
DEFAULT_BATCH_SIZE = 16
HF_CACHE_ROOT = os.path.join(os.path.dirname(__file__), "artifacts", "hf_cache")

os.environ.setdefault("HF_HOME", HF_CACHE_ROOT)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(HF_CACHE_ROOT, "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(HF_CACHE_ROOT, "transformers"))

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BertTokenizer,
    )

    BERT_DEPENDENCIES_AVAILABLE = True
except ImportError:
    torch = None
    DataLoader = object
    Dataset = object
    AutoModelForSequenceClassification = None
    AutoTokenizer = None
    BertTokenizer = None
    BERT_DEPENDENCIES_AVAILABLE = False

GOAL_PLAYBOOK = {
    "Maximize Engagement": {
        "hooks": [
            "What would you change about this?",
            "Most people miss this point.",
            "3 quick takeaways:",
            "If this topic matters to you, start here.",
        ],
        "ctas": [
            "What would you add?",
            "Reply with your take.",
            "Save this for your next post.",
        ],
    },
    "Grow Followers": {
        "hooks": [
            "Here is a practical insight worth following.",
            "A simple framework that is easy to remember.",
            "This is the kind of post people save and come back to.",
            "If you care about better systems, keep this close.",
        ],
        "ctas": [
            "Follow for more practical breakdowns.",
            "Share this with someone building in public.",
            "Keep this in your swipe file.",
        ],
    },
    "Promote Brand": {
        "hooks": [
            "Here is a clearer way to tell the story.",
            "Your brand should say it like this.",
            "A sharper launch angle:",
            "This is how the benefit should sound.",
        ],
        "ctas": [
            "Use this to make the value obvious.",
            "Turn this into your next launch post.",
            "Lead with the outcome, not the feature list.",
        ],
    },
    "Go Viral": {
        "hooks": [
            "Stop scrolling for a second.",
            "This is the angle people repeat.",
            "A clear take spreads faster than a clever one.",
            "This version is built to travel.",
        ],
        "ctas": [
            "Send this to the first person who needs it.",
            "Bookmark this before your next launch.",
            "Post this while the topic is still hot.",
        ],
    },
}

GENERATION_STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "announce",
    "announcing",
    "build",
    "create",
    "draft",
    "feel",
    "help",
    "make",
    "new",
    "post",
    "promote",
    "say",
    "share",
    "tweet",
    "want",
    "write",
}

GENERIC_HOOK_PREFIXES = (
    "a clear take spreads",
    "a sharper launch angle",
    "a simple framework",
    "here is a clearer way",
    "here is a practical insight",
    "if this topic matters",
    "if you care about",
    "most people miss",
    "stop scrolling",
    "this is how the benefit",
    "this is the angle",
    "this is the kind of post",
    "this version is built",
    "what changes when",
    "what is the part",
    "what would you change",
    "your brand should say it like this",
)

PROMPT_PREFIXES = (
    "tweet about",
    "write about",
    "post about",
    "i want to say",
    "i want to tweet about",
    "i want to post about",
    "help me write about",
)


@dataclass
class TweetModelBundle:
    """Artifacts for the persisted local BERT classifier."""

    tokenizer: Any
    model: Any
    accuracy: float
    roc_auc: float
    sample_size: int
    model_dir: str
    base_model_name: str
    trained_at: str


class EncodedTweetDataset(Dataset):
    """Simple torch dataset for tokenized tweets."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer: Any) -> None:
        encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_TOKEN_LENGTH,
            return_tensors="pt",
        )
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def bert_dependencies_available() -> bool:
    """Return whether torch/transformers are importable in this environment."""

    return BERT_DEPENDENCIES_AVAILABLE


def get_model_directory(base_dir: str | None = None) -> str:
    """Return the on-disk directory used for the saved BERT model."""

    root_dir = base_dir or os.path.dirname(__file__)
    return os.path.join(root_dir, BERT_MODEL_SUBDIR)


def _metadata_path(model_dir: str) -> str:
    return os.path.join(model_dir, BERT_METADATA_FILENAME)


def saved_model_exists(model_dir: str | None = None) -> bool:
    """Check whether a previously trained BERT model is already saved."""

    resolved_dir = model_dir or get_model_directory()
    if not os.path.isdir(resolved_dir):
        return False

    required_files = [
        os.path.join(resolved_dir, "config.json"),
        os.path.join(resolved_dir, "tokenizer_config.json"),
        _metadata_path(resolved_dir),
    ]
    has_weights = any(
        os.path.exists(os.path.join(resolved_dir, filename))
        for filename in ("model.safetensors", "pytorch_model.bin")
    )
    return has_weights and all(os.path.exists(path) for path in required_files)


def load_model_metadata(model_dir: str | None = None) -> Dict[str, Any] | None:
    """Load saved training metadata without loading the full BERT model."""

    resolved_dir = model_dir or get_model_directory()
    metadata_file = _metadata_path(resolved_dir)
    if not os.path.exists(metadata_file):
        return None

    with open(metadata_file, "r", encoding="utf-8") as file_pointer:
        return json.load(file_pointer)


def _ensure_bert_dependencies() -> None:
    if not BERT_DEPENDENCIES_AVAILABLE:
        raise RuntimeError(
            "BERT dependencies are missing. Install `torch`, `transformers`, and "
            "`safetensors` in the project virtual environment first."
        )


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _strip_prompt_prefix(prompt: str) -> str:
    cleaned = _normalize_text(prompt)
    lowered = cleaned.lower()
    for prefix in PROMPT_PREFIXES:
        if lowered.startswith(prefix):
            return cleaned[len(prefix) :].lstrip(" :-,")
    return cleaned


def _sentence_case(text: str) -> str:
    cleaned = _normalize_text(text)
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def _first_sentence(text: str) -> str:
    sentences = [
        item.strip(" :-,")
        for item in re.split(r"[.!?]+", _normalize_text(text))
        if item.strip()
    ]
    return sentences[0] if sentences else _normalize_text(text)


def _content_sentence(text: str) -> str:
    sentences = [
        item.strip(" :-,")
        for item in re.split(r"[.!?]+", _normalize_text(text))
        if item.strip()
    ]
    if not sentences:
        return _normalize_text(text)

    for sentence in sentences:
        lowered = sentence.lower()
        if not any(lowered.startswith(prefix) for prefix in GENERIC_HOOK_PREFIXES):
            return sentence
    return sentences[0]


def _truncate_words(text: str, max_words: int) -> str:
    words = _normalize_text(text).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(",;:-")


def _format_tweet(text: str) -> str:
    cleaned = _normalize_text(text)
    cleaned = re.sub(r"\s+([?.!,])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if len(cleaned) <= 280:
        return cleaned

    truncated = cleaned[:280]
    if " " in truncated:
        truncated = truncated.rsplit(" ", 1)[0]
    return truncated.rstrip(",;:-") + "..."


def extract_keywords(prompt: str, limit: int = 5) -> List[str]:
    """Pull out the most relevant prompt keywords for hooks and hashtags."""

    keywords: List[str] = []
    for token in re.findall(r"[A-Za-z][A-Za-z0-9']+", prompt.lower()):
        if token != "ai" and len(token) < 3:
            continue
        if token in GENERATION_STOPWORDS:
            continue
        if token not in keywords:
            keywords.append(token)
        if len(keywords) >= limit:
            break
    return keywords


def build_hashtags(keywords: List[str], limit: int = 2) -> List[str]:
    """Turn prompt keywords into simple, readable hashtags."""

    hashtags: List[str] = []
    has_compound_ai_tag = len(keywords) >= 2 and keywords[0] == "ai"
    if has_compound_ai_tag:
        hashtags.append(f"#AI{keywords[1].capitalize()}")

    for keyword in keywords:
        if has_compound_ai_tag and keyword == "ai":
            continue
        parts = re.split(r"[^A-Za-z0-9]+", keyword)
        tag = "#AI" if keyword == "ai" else "#" + "".join(
            part.capitalize() for part in parts if part
        )
        if len(tag) <= 2:
            continue
        if tag.lower() not in {item.lower() for item in hashtags}:
            hashtags.append(tag)
        if len(hashtags) >= limit:
            break
    return hashtags


def _clean_generation_prompt(prompt: str) -> str:
    cleaned = _strip_prompt_prefix(prompt)
    cleaned = re.sub(
        r"^(announce|announcing|create|draft|generate|help|post|promote|share|write)\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip(" :-,")
    cleaned = re.sub(
        r"\band make (?:it|the tweet)(?: feel)? ([A-Za-z ]+)",
        r"with a \1 angle",
        cleaned,
        flags=re.IGNORECASE,
    )
    return _normalize_text(cleaned)


def _core_message(prompt: str) -> str:
    stripped = _clean_generation_prompt(prompt)
    sentences = [
        item.strip(" :-,") for item in re.split(r"[.!?]+", stripped) if item.strip()
    ]
    if not sentences:
        return ""

    core = " ".join(sentences[:2])
    core = _truncate_words(core, 24)
    return _sentence_case(core.rstrip(".!?"))


def _build_style_profile(prompt: str) -> Dict[str, float]:
    """Use lightweight prompt hints for generation defaults."""

    normalized_prompt = _normalize_text(prompt)
    keywords = extract_keywords(normalized_prompt)
    return {
        "question_ratio": 0.45 if "?" in normalized_prompt else 0.25,
        "average_hashtags": 1.1 if len(keywords) >= 2 else 0.7,
        "average_length": 145.0,
        "exclamation_ratio": 0.25 if "!" in normalized_prompt else 0.15,
    }


def _get_training_frame(
    dataframe: pd.DataFrame,
    max_samples: int = DEFAULT_MAX_TRAIN_SAMPLES,
) -> pd.DataFrame:
    training_frame = dataframe[["text", "sentiment_numeric"]].dropna().copy()
    training_frame["text"] = training_frame["text"].fillna("").astype(str).str.strip()
    training_frame = training_frame[training_frame["text"] != ""].reset_index(drop=True)

    if training_frame.empty:
        raise ValueError("Cannot train BERT without tweet text.")
    if training_frame["sentiment_numeric"].nunique() < 2:
        raise ValueError("BERT training requires at least two sentiment classes.")

    if len(training_frame) > max_samples:
        training_frame, _ = train_test_split(
            training_frame,
            train_size=max_samples,
            stratify=training_frame["sentiment_numeric"],
            random_state=42,
        )

    return training_frame.reset_index(drop=True)


def _get_device() -> Any:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _run_training_epoch(
    model: Any,
    dataloader: Any,
    optimizer: Any,
    device: Any,
) -> None:
    model.train()
    for batch in dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        outputs.loss.backward()
        optimizer.step()


def _evaluate_model(model: Any, dataloader: Any, device: Any) -> tuple[float, float]:
    model.eval()
    all_probabilities: List[float] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["labels"].cpu().numpy().tolist()
            inputs = {
                key: value.to(device)
                for key, value in batch.items()
                if key != "labels"
            }
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()

            all_labels.extend(labels)
            all_probabilities.extend(probabilities)

    predictions = [1 if probability >= 0.5 else 0 for probability in all_probabilities]
    accuracy = float(accuracy_score(all_labels, predictions))
    if len(set(all_labels)) > 1:
        roc_auc = float(roc_auc_score(all_labels, all_probabilities))
    else:
        roc_auc = accuracy
    return accuracy, roc_auc


def _build_bundle_from_loaded_assets(
    model_dir: str,
    tokenizer: Any,
    model: Any,
    metadata: Dict[str, Any],
) -> TweetModelBundle:
    model.eval()
    return TweetModelBundle(
        tokenizer=tokenizer,
        model=model,
        accuracy=float(metadata.get("accuracy", 0.0)),
        roc_auc=float(metadata.get("roc_auc", 0.0)),
        sample_size=int(metadata.get("sample_size", 0)),
        model_dir=model_dir,
        base_model_name=str(metadata.get("base_model_name", BERT_BASE_MODEL)),
        trained_at=str(metadata.get("trained_at", "")),
    )


def load_saved_tweet_model(model_dir: str | None = None) -> TweetModelBundle | None:
    """Load the previously fine-tuned BERT model from disk."""

    _ensure_bert_dependencies()

    resolved_dir = model_dir or get_model_directory()
    if not saved_model_exists(resolved_dir):
        return None

    metadata = load_model_metadata(resolved_dir)
    if metadata is None:
        return None

    tokenizer = BertTokenizer.from_pretrained(resolved_dir)
    model = AutoModelForSequenceClassification.from_pretrained(resolved_dir)
    return _build_bundle_from_loaded_assets(resolved_dir, tokenizer, model, metadata)


def train_tweet_model(
    dataframe: pd.DataFrame,
    model_dir: str | None = None,
    force_retrain: bool = False,
    max_samples: int = DEFAULT_MAX_TRAIN_SAMPLES,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> TweetModelBundle:
    """Fine-tune BERT once and save the model for future app runs."""

    _ensure_bert_dependencies()

    resolved_dir = model_dir or get_model_directory()
    if saved_model_exists(resolved_dir) and not force_retrain:
        loaded_bundle = load_saved_tweet_model(resolved_dir)
        if loaded_bundle is not None:
            return loaded_bundle

    training_frame = _get_training_frame(dataframe, max_samples=max_samples)
    train_frame, test_frame = train_test_split(
        training_frame,
        test_size=0.2,
        stratify=training_frame["sentiment_numeric"],
        random_state=42,
    )

    tokenizer = BertTokenizer.from_pretrained(BERT_BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BERT_BASE_MODEL,
        num_labels=2,
    )
    device = _get_device()
    model.to(device)

    train_dataset = EncodedTweetDataset(
        train_frame["text"].tolist(),
        train_frame["sentiment_numeric"].astype(int).tolist(),
        tokenizer,
    )
    test_dataset = EncodedTweetDataset(
        test_frame["text"].tolist(),
        test_frame["sentiment_numeric"].astype(int).tolist(),
        tokenizer,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    for _ in range(max(1, int(epochs))):
        _run_training_epoch(model, train_loader, optimizer, device)

    accuracy, roc_auc = _evaluate_model(model, test_loader, device)

    os.makedirs(resolved_dir, exist_ok=True)
    model.save_pretrained(resolved_dir)
    tokenizer.save_pretrained(resolved_dir)

    metadata = {
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "sample_size": len(training_frame),
        "base_model_name": BERT_BASE_MODEL,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "epochs": max(1, int(epochs)),
        "batch_size": batch_size,
        "max_samples": max_samples,
    }
    with open(_metadata_path(resolved_dir), "w", encoding="utf-8") as file_pointer:
        json.dump(metadata, file_pointer, indent=2)

    return _build_bundle_from_loaded_assets(resolved_dir, tokenizer, model, metadata)


def predict_positive_probability(
    model_bundle: TweetModelBundle | None,
    text: str,
) -> float:
    """Estimate how positively the saved BERT model reads a tweet."""

    cleaned = _normalize_text(text)
    if not cleaned or model_bundle is None:
        return 0.5

    device = next(model_bundle.model.parameters()).device
    encoded = model_bundle.tokenizer(
        [cleaned],
        truncation=True,
        padding=True,
        max_length=MAX_TOKEN_LENGTH,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    model_bundle.model.eval()
    with torch.no_grad():
        logits = model_bundle.model(**encoded).logits
        probability = torch.softmax(logits, dim=1)[0, 1].item()
    return float(probability)


def _candidate_score(
    candidate: str,
    keywords: List[str],
    model_bundle: TweetModelBundle | None,
) -> float:
    """Rank generated candidates before showing them in the UI."""

    tone_score = predict_positive_probability(model_bundle, candidate)
    keyword_hits = sum(1 for keyword in keywords if keyword.lower() in candidate.lower())
    keyword_score = keyword_hits / max(len(keywords), 1)
    length_score = max(0.0, 1.0 - abs(len(candidate) - 145) / 145)
    return (tone_score * 0.5) + (keyword_score * 0.3) + (length_score * 0.2)


def _deduplicate_keep_order(candidates: List[str]) -> List[str]:
    seen: set[str] = set()
    unique_candidates: List[str] = []
    for candidate in candidates:
        normalized = candidate.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_candidates.append(candidate)
    return unique_candidates


def generate_candidate_tweets(
    prompt: str,
    goal: str,
    model_bundle: TweetModelBundle | None = None,
    limit: int = 4,
) -> List[str]:
    """Generate multiple draft starters from a user prompt."""

    cleaned_prompt = _strip_prompt_prefix(prompt)
    if not cleaned_prompt:
        return []

    cleaned_prompt = _clean_generation_prompt(cleaned_prompt)
    keywords = extract_keywords(cleaned_prompt)
    style_profile = _build_style_profile(cleaned_prompt)
    hashtags = build_hashtags(
        keywords,
        limit=2 if style_profile["average_hashtags"] >= 1 else 1,
    )
    hashtag_text = " ".join(hashtags)
    core = _core_message(cleaned_prompt)
    blueprint = GOAL_PLAYBOOK.get(goal, GOAL_PLAYBOOK["Maximize Engagement"])

    candidate_texts = [
        f"{blueprint['hooks'][0]} {core}. {blueprint['ctas'][0]} {hashtag_text}",
        f"{blueprint['hooks'][1]} {core}. {blueprint['ctas'][1]} {hashtag_text}",
        f"{blueprint['hooks'][2]} {core}. {blueprint['ctas'][2]} {hashtag_text}",
        f"{blueprint['hooks'][3]} {core}. {blueprint['ctas'][0]} {hashtag_text}",
    ]

    if style_profile["question_ratio"] >= 0.45:
        candidate_texts.append(
            f"What is the part people keep missing here? {core}. {blueprint['ctas'][1]} {hashtag_text}"
        )
    if style_profile["exclamation_ratio"] >= 0.25:
        candidate_texts.append(
            f"{_sentence_case(core)}. This is more useful than it looks. {blueprint['ctas'][2]} {hashtag_text}"
        )

    formatted_candidates = [
        _format_tweet(candidate.replace("  ", " ").strip())
        for candidate in candidate_texts
        if candidate.strip()
    ]
    formatted_candidates = _deduplicate_keep_order(formatted_candidates)

    ranked = sorted(
        formatted_candidates,
        key=lambda candidate: _candidate_score(candidate, keywords, model_bundle),
        reverse=True,
    )
    return ranked[:limit]


def suggest_improvements(
    tweet: str,
    goal: str,
    model_bundle: TweetModelBundle | None = None,
) -> List[str]:
    """Create actionable revision guidance for a tweet draft."""

    features = extract_features(tweet)
    tone_score = predict_positive_probability(model_bundle, tweet)
    suggestions: List[str] = []

    if features["hook_strength"] < 0.55:
        suggestions.append(
            "Strengthen the opening with a question, number, or bold claim in the first line."
        )
    if features["clarity"] < 0.75:
        suggestions.append(
            "Tighten the tweet to one main idea and keep the total length close to 80 to 180 characters."
        )
    if features["emotional_pull"] < 0.40:
        suggestions.append(
            "Add a stronger emotion cue or reaction word so the post feels more vivid and memorable."
        )
    if features["readability"] < 0.75:
        suggestions.append(
            "Use shorter words or a cleaner call to action so the tweet reads faster on first glance."
        )
    if features["hashtag_score"] < 0.80:
        suggestions.append(
            "Use one or two focused hashtags instead of none or too many broad ones."
        )
    if tone_score < 0.55:
        suggestions.append(
            "The saved BERT model reads the tone as muted, so consider more confident and positive wording."
        )

    goal_specific = {
        "Maximize Engagement": "Invite a reply or opinion so the tweet feels conversational.",
        "Grow Followers": "Make the value of following you more obvious with a repeatable insight angle.",
        "Promote Brand": "Name the outcome or user benefit more clearly so the message feels brand-owned.",
        "Go Viral": "Sharpen the contrast or surprise factor so the tweet is easier to reshare quickly.",
    }
    suggestions.append(goal_specific.get(goal, goal_specific["Maximize Engagement"]))

    deduped: List[str] = []
    for suggestion in suggestions:
        if suggestion not in deduped:
            deduped.append(suggestion)
    return deduped[:4]


def generate_refined_tweets(
    base_tweet: str,
    goal: str,
    model_bundle: TweetModelBundle | None = None,
    limit: int = 4,
) -> List[str]:
    """Generate improved variants based on the current strongest draft."""

    cleaned_tweet = _normalize_text(base_tweet)
    if not cleaned_tweet:
        return []

    base_statement = _sentence_case(_truncate_words(_content_sentence(cleaned_tweet), 18))
    keywords = extract_keywords(base_statement)
    hashtags = build_hashtags(keywords, limit=2)
    hashtag_text = " ".join(hashtags)
    blueprint = GOAL_PLAYBOOK.get(goal, GOAL_PLAYBOOK["Maximize Engagement"])
    suggestions = suggest_improvements(cleaned_tweet, goal, model_bundle)
    features = extract_features(cleaned_tweet)

    variants: List[str] = []

    if any("opening" in suggestion or "question" in suggestion for suggestion in suggestions):
        variants.append(
            f"What changes when you get the framing right? {base_statement}. {blueprint['ctas'][0]} {hashtag_text}"
        )
    if features["clarity"] < 0.75:
        variants.append(f"{base_statement}. {blueprint['ctas'][1]} {hashtag_text}")
    if features["emotional_pull"] < 0.40:
        variants.append(
            f"{base_statement}. This is the part that surprises most people. {blueprint['ctas'][2]} {hashtag_text}"
        )
    if features["hashtag_score"] < 0.80:
        variants.append(f"{base_statement}. {blueprint['ctas'][0]} {hashtag_text}")

    variants.extend(
        [
            f"{blueprint['hooks'][0]} {base_statement}. {blueprint['ctas'][0]} {hashtag_text}",
            f"{blueprint['hooks'][1]} {base_statement}. {blueprint['ctas'][1]} {hashtag_text}",
            f"{blueprint['hooks'][3]} {base_statement}. {blueprint['ctas'][2]} {hashtag_text}",
        ]
    )

    formatted_variants = [
        _format_tweet(variant.replace("  ", " ").strip())
        for variant in variants
        if variant.strip()
    ]
    formatted_variants = _deduplicate_keep_order(formatted_variants)
    ranked = sorted(
        formatted_variants,
        key=lambda candidate: _candidate_score(candidate, keywords, model_bundle),
        reverse=True,
    )
    return ranked[:limit]
