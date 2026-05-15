"""Dataset loading and feature engineering for Sentiment140."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import emoji


DATASET_COLUMNS = ["target", "ids", "date", "flag", "user", "text"]


@st.cache_data(show_spinner=False)
def load_dataset(filepath: str) -> pd.DataFrame:
    """Load and prepare a performance-friendly Sentiment140 sample."""

    try:
        dataframe = pd.read_csv(
            filepath,
            encoding="latin-1",
            header=None,
            names=DATASET_COLUMNS,
        )
    except FileNotFoundError:
        st.warning(
            "Sentiment140 dataset not found. The optimizer still works, "
            "but Dataset Explorer charts are disabled until "
            "`training.1600000.processed.noemoticon.csv` is present."
        )
        return pd.DataFrame(columns=DATASET_COLUMNS)

    dataframe["text"] = dataframe["text"].fillna("").astype(str).str.strip()
    if len(dataframe) > 50_000:
        dataframe = dataframe.sample(n=50_000, random_state=42).reset_index(drop=True)
    else:
        dataframe = dataframe.reset_index(drop=True)

    dataframe["target"] = dataframe["target"].map({0: "Negative", 4: "Positive"})
    dataframe = dataframe.dropna(subset=["target"]).reset_index(drop=True)

    dataframe["tweet_length"] = dataframe["text"].str.len()
    dataframe["word_count"] = dataframe["text"].str.split().str.len()
    dataframe["hashtag_count"] = dataframe["text"].str.count(r"#")
    dataframe["has_emoji"] = dataframe["text"].apply(
        lambda value: bool(emoji.emoji_list(value))
    )
    dataframe["has_question"] = dataframe["text"].str.contains(r"\?", regex=True)
    dataframe["sentiment_numeric"] = dataframe["target"].map(
        {"Negative": 0, "Positive": 1}
    )

    return dataframe
