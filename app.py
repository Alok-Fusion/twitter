"""Streamlit app for Monte Carlo tweet optimization."""

from __future__ import annotations

import hashlib
import html
import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from data_loader import load_dataset
from monte_carlo import GOAL_WEIGHTS, MonteCarloOptimizer
from tweet_model import (
    TweetModelBundle,
    bert_dependencies_available,
    generate_candidate_tweets,
    generate_refined_tweets,
    get_model_directory,
    load_model_metadata,
    load_saved_tweet_model,
    predict_positive_probability,
    saved_model_exists,
    suggest_improvements,
    train_tweet_model,
)


st.set_page_config(
    page_title="Monte Carlo Tweet Optimizer",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)


DATASET_FILENAME = "training.1600000.processed.noemoticon.csv"
THEME_BLUE = "#1DA1F2"
POSITIVE_GREEN = "#17BF63"
NEGATIVE_CORAL = "#F45D5D"
INK = "#0F1419"
MUTED = "#657786"
SURFACE = "#F7FBFF"

FEATURE_LABELS = {
    "hook_strength": "Hook Strength",
    "clarity": "Clarity",
    "emotional_pull": "Emotional Pull",
    "readability": "Readability",
    "hashtag_score": "Hashtag Strategy",
}

FEATURE_CHIP_COLORS = {
    "hook_strength": "#E8F5FE",
    "clarity": "#EDF7FF",
    "emotional_pull": "#FFF1F1",
    "readability": "#EEF8F1",
    "hashtag_score": "#F3F5F7",
}


def inject_custom_css() -> None:
    """Apply the app's visual styling."""

    st.markdown(
        f"""
        <style>
            :root {{
                --twitter-blue: {THEME_BLUE};
                --ink: {INK};
                --muted: {MUTED};
                --surface: {SURFACE};
                --positive: {POSITIVE_GREEN};
                --negative: {NEGATIVE_CORAL};
            }}
            .stApp {{
                background:
                    radial-gradient(circle at top right, rgba(29,161,242,0.14), transparent 28%),
                    linear-gradient(180deg, #F8FCFF 0%, #FFFFFF 28%, #F7FBFF 100%);
            }}
            .main .block-container {{
                padding-top: 2rem;
                padding-bottom: 2rem;
                max-width: 1260px;
            }}
            section[data-testid="stSidebar"] {{
                background: linear-gradient(180deg, #0E1F2D 0%, #15344A 100%);
                color: white;
            }}
            section[data-testid="stSidebar"] * {{
                color: white;
            }}
            .sidebar-brand {{
                padding: 1.15rem 1rem;
                border: 1px solid rgba(255,255,255,0.12);
                border-radius: 18px;
                background: linear-gradient(135deg, rgba(29,161,242,0.28), rgba(255,255,255,0.08));
                margin-bottom: 1rem;
            }}
            .sidebar-brand h2 {{
                margin: 0 0 0.35rem 0;
                font-size: 1.4rem;
            }}
            .sidebar-brand p {{
                margin: 0;
                line-height: 1.45;
                color: rgba(255,255,255,0.85);
            }}
            .status-pill {{
                padding: 0.7rem 0.9rem;
                border-radius: 999px;
                font-weight: 600;
                font-size: 0.92rem;
                margin-top: 0.35rem;
                display: inline-block;
            }}
            .status-pill.loaded {{
                background: rgba(23,191,99,0.18);
                border: 1px solid rgba(23,191,99,0.4);
            }}
            .status-pill.missing {{
                background: rgba(244,93,93,0.18);
                border: 1px solid rgba(244,93,93,0.35);
            }}
            .hero-card {{
                background: rgba(255,255,255,0.88);
                backdrop-filter: blur(10px);
                border: 1px solid rgba(29,161,242,0.14);
                border-radius: 24px;
                padding: 1.5rem 1.6rem;
                box-shadow: 0 20px 45px rgba(15,20,25,0.06);
                margin-bottom: 1rem;
            }}
            .hero-card h1 {{
                margin: 0 0 0.5rem 0;
                color: var(--ink);
                font-size: 2rem;
            }}
            .hero-card p {{
                margin: 0;
                color: var(--muted);
                line-height: 1.6;
                font-size: 1rem;
            }}
            .winner-card {{
                background: linear-gradient(135deg, rgba(29,161,242,0.12), rgba(255,255,255,0.97));
                border: 1px solid rgba(29,161,242,0.22);
                border-radius: 24px;
                padding: 1.5rem;
                box-shadow: 0 16px 38px rgba(29,161,242,0.12);
            }}
            .winner-card h3 {{
                margin: 0 0 0.7rem 0;
                font-size: 1.3rem;
                color: var(--ink);
            }}
            .winner-card p {{
                margin: 0 0 1rem 0;
                color: var(--ink);
                line-height: 1.6;
                font-size: 1rem;
            }}
            .winner-meta {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.6rem;
                margin-bottom: 1rem;
            }}
            .winner-chip {{
                background: white;
                border: 1px solid rgba(29,161,242,0.18);
                border-radius: 999px;
                padding: 0.45rem 0.8rem;
                font-size: 0.9rem;
                color: var(--ink);
            }}
            .rank-card {{
                background: white;
                border: 1px solid rgba(15,20,25,0.08);
                border-radius: 18px;
                padding: 1rem 1.1rem;
                margin-bottom: 0.9rem;
                box-shadow: 0 10px 24px rgba(15,20,25,0.04);
            }}
            .rank-card h4 {{
                margin: 0 0 0.35rem 0;
                color: var(--ink);
            }}
            .rank-card p {{
                margin: 0 0 0.8rem 0;
                color: var(--ink);
                line-height: 1.55;
            }}
            .metric-chip-row {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
            }}
            .metric-chip {{
                border-radius: 999px;
                padding: 0.42rem 0.7rem;
                font-size: 0.85rem;
                font-weight: 600;
                border: 1px solid rgba(15,20,25,0.06);
            }}
            .info-card {{
                background: white;
                border: 1px dashed rgba(29,161,242,0.35);
                border-radius: 18px;
                padding: 1.2rem;
            }}
            div[data-testid="stForm"] {{
                border: 1px solid rgba(29,161,242,0.14);
                border-radius: 22px;
                padding: 1rem 1rem 0.2rem 1rem;
                background: rgba(255,255,255,0.9);
            }}
            .stButton > button, .stDownloadButton > button {{
                border-radius: 999px;
                border: none;
                background: linear-gradient(135deg, {THEME_BLUE}, #38B6FF);
                color: white;
                font-weight: 700;
                padding: 0.65rem 1.2rem;
                box-shadow: 0 12px 24px rgba(29,161,242,0.2);
            }}
            .stTabs [data-baseweb="tab-list"] {{
                gap: 0.75rem;
            }}
            .stTabs [data-baseweb="tab"] {{
                border-radius: 999px;
                padding: 0.65rem 1rem;
                background: rgba(29,161,242,0.08);
                color: var(--ink);
            }}
            .stTabs [aria-selected="true"] {{
                background: linear-gradient(135deg, rgba(29,161,242,0.16), rgba(29,161,242,0.08));
                color: var(--ink);
                font-weight: 700;
            }}
            .copy-button-wrapper button {{
                width: 100%;
                background: linear-gradient(135deg, #0E8FE0, #1DA1F2);
                color: white;
                border: none;
                border-radius: 999px;
                padding: 0.75rem 1rem;
                font-weight: 700;
                cursor: pointer;
                box-shadow: 0 12px 24px rgba(29,161,242,0.18);
            }}
            .copy-button-wrapper button:hover {{
                filter: brightness(1.03);
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_dataset_path() -> str:
    """Return the local Sentiment140 file path."""

    return os.path.join(os.path.dirname(__file__), DATASET_FILENAME)


def get_saved_model_dir() -> str:
    """Return the project-local directory for the saved BERT model."""

    return get_model_directory(os.path.dirname(__file__))


def get_model_fingerprint(model_dir: str) -> float:
    """Return a stable cache key that changes whenever saved model metadata changes."""

    metadata = load_model_metadata(model_dir)
    if metadata is None:
        return 0.0

    metadata_path = os.path.join(model_dir, "metadata.json")
    if not os.path.exists(metadata_path):
        return 0.0
    return os.path.getmtime(metadata_path)


@st.cache_resource(show_spinner=False)
def load_cached_saved_model(
    model_dir: str,
    model_fingerprint: float,
) -> TweetModelBundle | None:
    """Load the saved BERT model once per model version."""

    del model_fingerprint
    return load_saved_tweet_model(model_dir)


def resolve_local_model(
    dataset: pd.DataFrame,
    dataset_path: str,
    force_train: bool = False,
) -> TweetModelBundle | None:
    """Load the saved BERT model or train it once if requested and missing."""

    del dataset_path
    model_dir = get_saved_model_dir()
    if saved_model_exists(model_dir):
        return load_cached_saved_model(model_dir, get_model_fingerprint(model_dir))

    if not force_train or dataset.empty:
        return None

    if not bert_dependencies_available():
        raise RuntimeError(
            "BERT dependencies are not installed yet. Install `torch`, `transformers`, "
            "and `safetensors` in the project virtual environment first."
        )

    with st.spinner(
        "Training the BERT model on Sentiment140. This runs once and future sessions will reuse the saved model..."
    ):
        train_tweet_model(dataset, model_dir=model_dir, force_retrain=False)

    load_cached_saved_model.clear()
    return load_cached_saved_model(model_dir, get_model_fingerprint(model_dir))


def populate_draft_inputs(drafts: List[str]) -> None:
    """Queue generated or refined drafts for the next rerun."""

    cleaned_drafts = [draft.strip() for draft in drafts if draft and draft.strip()]
    st.session_state["pending_draft_inputs"] = cleaned_drafts


def apply_pending_draft_inputs() -> None:
    """Apply queued drafts before tweet input widgets are instantiated."""

    if "pending_draft_inputs" not in st.session_state:
        return

    cleaned_drafts = st.session_state.pop("pending_draft_inputs")
    for index in range(6):
        st.session_state[f"tweet_input_{index}"] = (
            cleaned_drafts[index] if index < len(cleaned_drafts) else ""
        )


def run_simulation(goal: str, iterations: int, tweets: List[str], source_label: str) -> None:
    """Run the Monte Carlo optimizer and persist the latest result set."""

    optimizer = MonteCarloOptimizer(goal=goal, iterations=iterations)
    st.session_state["optimization_results"] = optimizer.run(tweets)
    st.session_state["last_goal"] = goal
    st.session_state["last_iterations"] = iterations
    st.session_state["last_simulation_source"] = source_label


@st.cache_data(show_spinner=False)
def compute_top_hashtags(dataframe: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Extract the most common hashtags in the sampled dataset."""

    hashtags = (
        dataframe["text"]
        .str.findall(r"#(\w+)")
        .explode()
        .dropna()
        .str.lower()
        .value_counts()
        .head(top_n)
        .reset_index()
    )
    if hashtags.empty:
        return pd.DataFrame(columns=["hashtag", "count"])

    hashtags.columns = ["hashtag", "count"]
    hashtags["hashtag"] = "#" + hashtags["hashtag"]
    return hashtags


@st.cache_data(show_spinner=False)
def build_correlation_frame(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Aggregate tweet length against sentiment for correlation analysis."""

    correlation_frame = dataframe[["tweet_length", "sentiment_numeric", "target"]].copy()
    correlation_frame["length_bucket"] = (correlation_frame["tweet_length"] // 10) * 10
    return (
        correlation_frame.groupby("length_bucket", as_index=False)
        .agg(
            positive_rate=("sentiment_numeric", "mean"),
            average_length=("tweet_length", "mean"),
        )
        .sort_values("average_length")
    )


def build_plotly_layout(figure: go.Figure, title: str) -> go.Figure:
    """Apply a consistent Plotly theme."""

    figure.update_layout(
        title=title,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Avenir Next, Segoe UI, sans-serif", "color": INK},
        colorway=[THEME_BLUE, POSITIVE_GREEN, NEGATIVE_CORAL, "#6C7A89", "#FFB703"],
        margin=dict(l=30, r=30, t=60, b=30),
        title_font=dict(size=18),
    )
    return figure


def build_feature_chart(result: Dict[str, object]) -> go.Figure:
    """Create a horizontal feature breakdown chart for the winning tweet."""

    feature_scores = result["feature_scores"]
    chart_data = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[name] for name in feature_scores.keys()],
            "Score": [score * 100 for score in feature_scores.values()],
        }
    ).sort_values("Score")

    figure = px.bar(
        chart_data,
        x="Score",
        y="Feature",
        orientation="h",
        text="Score",
        color="Score",
        color_continuous_scale=[
            [0.0, "#CFEFFF"],
            [0.5, "#65C6FF"],
            [1.0, THEME_BLUE],
        ],
    )
    figure.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    figure.update_coloraxes(showscale=False)
    figure.update_xaxes(range=[0, 100], title="Average Simulated Feature Score")
    figure.update_yaxes(title=None)
    return build_plotly_layout(figure, "Winning Tweet Feature Breakdown")


def build_histogram(dataframe: pd.DataFrame) -> go.Figure:
    """Plot the distribution of tweet lengths."""

    figure = px.histogram(
        dataframe,
        x="tweet_length",
        color="target",
        nbins=40,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map={"Positive": THEME_BLUE, "Negative": NEGATIVE_CORAL},
    )
    figure.update_xaxes(title="Tweet Length (characters)")
    figure.update_yaxes(title="Tweet Count")
    return build_plotly_layout(figure, "Tweet Length Distribution")


def build_sentiment_pie(dataframe: pd.DataFrame) -> go.Figure:
    """Plot the sentiment mix in the sampled dataset."""

    sentiment_counts = (
        dataframe["target"].value_counts().rename_axis("Sentiment").reset_index(name="Count")
    )
    figure = px.pie(
        sentiment_counts,
        values="Count",
        names="Sentiment",
        hole=0.45,
        color="Sentiment",
        color_discrete_map={"Positive": THEME_BLUE, "Negative": NEGATIVE_CORAL},
    )
    figure.update_traces(textposition="inside", textinfo="percent+label")
    return build_plotly_layout(figure, "Sentiment Breakdown")


def build_average_word_count_chart(dataframe: pd.DataFrame) -> go.Figure:
    """Compare average word count by sentiment label."""

    averages = (
        dataframe.groupby("target", as_index=False)["word_count"]
        .mean()
        .rename(columns={"target": "Sentiment", "word_count": "Average Word Count"})
    )
    figure = px.bar(
        averages,
        x="Sentiment",
        y="Average Word Count",
        color="Sentiment",
        text="Average Word Count",
        color_discrete_map={"Positive": THEME_BLUE, "Negative": NEGATIVE_CORAL},
    )
    figure.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    figure.update_xaxes(title=None)
    return build_plotly_layout(figure, "Average Word Count by Sentiment")


def build_hashtag_chart(dataframe: pd.DataFrame) -> go.Figure:
    """Plot the most frequently used hashtags."""

    hashtags = compute_top_hashtags(dataframe)
    if hashtags.empty:
        figure = go.Figure()
        figure.add_annotation(
            text="No hashtags found in the sampled dataset.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=16, color=MUTED),
        )
        return build_plotly_layout(figure, "Top Hashtags")

    figure = px.bar(
        hashtags.sort_values("count"),
        x="count",
        y="hashtag",
        orientation="h",
        text="count",
        color="count",
        color_continuous_scale=[
            [0.0, "#DCEFFF"],
            [0.5, "#7BCBFF"],
            [1.0, THEME_BLUE],
        ],
    )
    figure.update_traces(textposition="outside")
    figure.update_coloraxes(showscale=False)
    figure.update_xaxes(title="Mentions")
    figure.update_yaxes(title=None)
    return build_plotly_layout(figure, "Top Hashtags")


def build_correlation_chart(dataframe: pd.DataFrame) -> go.Figure:
    """Visualize the relationship between tweet length and sentiment."""

    sampled = dataframe.sample(
        n=min(len(dataframe), 4000),
        random_state=42,
    ).copy()
    rng = np.random.default_rng(42)
    sampled["sentiment_jitter"] = sampled["sentiment_numeric"] + rng.normal(
        0, 0.035, len(sampled)
    )

    trend = build_correlation_frame(dataframe)
    correlation = dataframe["tweet_length"].corr(dataframe["sentiment_numeric"])

    figure = go.Figure()
    for sentiment, color in (("Positive", THEME_BLUE), ("Negative", NEGATIVE_CORAL)):
        subset = sampled[sampled["target"] == sentiment]
        figure.add_trace(
            go.Scattergl(
                x=subset["tweet_length"],
                y=subset["sentiment_jitter"],
                mode="markers",
                name=sentiment,
                marker=dict(color=color, size=7, opacity=0.22),
                hovertemplate="Length: %{x}<br>Sentiment: "
                + sentiment
                + "<extra></extra>",
            )
        )

    figure.add_trace(
        go.Scatter(
            x=trend["average_length"],
            y=trend["positive_rate"],
            mode="lines+markers",
            name="Positive Rate Trend",
            line=dict(color=POSITIVE_GREEN, width=3),
            marker=dict(size=7),
            hovertemplate="Avg length: %{x:.0f}<br>Positive rate: %{y:.2f}<extra></extra>",
        )
    )
    figure.update_yaxes(
        range=[-0.1, 1.1],
        tickvals=[0, 1],
        ticktext=["Negative", "Positive"],
        title="Sentiment",
    )
    figure.update_xaxes(title="Tweet Length (characters)")
    return build_plotly_layout(
        figure,
        f"Tweet Length vs. Sentiment Correlation (r = {correlation:.3f})",
    )


def build_flowchart(iterations: int) -> go.Figure:
    """Render the simulation pipeline as a Plotly flowchart."""

    steps = [
        ("Tweet Input", "#E8F5FE"),
        ("Feature Extraction", "#D9F1FF"),
        (f"{iterations:,} Iterations\nwith Gaussian Noise", "#CAEAFE"),
        ("Score Distribution", "#B9E2FD"),
        ("Ranked Output", "#A7DBFC"),
    ]
    x_positions = [0.1, 0.3, 0.5, 0.7, 0.9]
    figure = go.Figure()

    for x_position, (label, fill_color) in zip(x_positions, steps):
        figure.add_shape(
            type="rect",
            x0=x_position - 0.08,
            x1=x_position + 0.08,
            y0=0.38,
            y1=0.62,
            line=dict(color=THEME_BLUE, width=2),
            fillcolor=fill_color,
            layer="below",
        )
        figure.add_annotation(
            x=x_position,
            y=0.5,
            text=label.replace("\n", "<br>"),
            showarrow=False,
            font=dict(size=14, color=INK),
        )

    for start, end in zip(x_positions[:-1], x_positions[1:]):
        figure.add_annotation(
            x=end - 0.09,
            y=0.5,
            ax=start + 0.09,
            ay=0.5,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.2,
            arrowwidth=2,
            arrowcolor=THEME_BLUE,
        )

    figure.update_xaxes(visible=False, range=[0, 1])
    figure.update_yaxes(visible=False, range=[0, 1])
    figure.update_layout(
        title="Monte Carlo Simulation Pipeline",
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=70, b=10),
        height=300,
    )
    return figure


def render_copy_button(tweet_text: str) -> None:
    """Embed a clipboard button for the winning tweet."""

    button_id = hashlib.md5(tweet_text.encode("utf-8")).hexdigest()[:12]
    payload = json.dumps(tweet_text)
    components.html(
        f"""
        <div class="copy-button-wrapper">
            <button id="copy-{button_id}" onclick='copyTweet{button_id}()'>
                Copy Winner Tweet
            </button>
        </div>
        <script>
            function copyTweet{button_id}() {{
                const button = document.getElementById("copy-{button_id}");
                const originalLabel = button.innerText;
                navigator.clipboard.writeText({payload}).then(function() {{
                    button.innerText = "Copied to clipboard";
                    setTimeout(function() {{
                        button.innerText = originalLabel;
                    }}, 1600);
                }});
            }}
        </script>
        """,
        height=60,
    )


def render_winner_card(result: Dict[str, object]) -> None:
    """Display the top-ranked tweet in a highlighted card."""

    lower_ci, upper_ci = result["confidence_interval"]
    st.markdown(
        f"""
        <div class="winner-card">
            <h3>🏆 Top Draft Recommendation</h3>
            <p>{html.escape(result["tweet"])}</p>
            <div class="winner-meta">
                <div class="winner-chip">Mean Score: {result["mean_score"] * 100:.2f}</div>
                <div class="winner-chip">Std Dev: {result["std_dev"] * 100:.2f}</div>
                <div class="winner-chip">95% CI: {lower_ci * 100:.2f} - {upper_ci * 100:.2f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_rank_card(result: Dict[str, object]) -> None:
    """Display a ranked tweet card for non-winning drafts."""

    chips: List[str] = []
    for feature_name, score in result["feature_scores"].items():
        chips.append(
            f'<span class="metric-chip" '
            f'style="background:{FEATURE_CHIP_COLORS[feature_name]}; color:{INK};">'
            f'{FEATURE_LABELS[feature_name]}: {score * 100:.1f}'
            f"</span>"
        )

    lower_ci, upper_ci = result["confidence_interval"]
    st.markdown(
        f"""
        <div class="rank-card">
            <h4>#{result["rank"]} · Score {result["mean_score"] * 100:.2f}</h4>
            <p>{html.escape(result["tweet"])}</p>
            <div class="metric-chip-row">{' '.join(chips)}</div>
            <p style="margin-top:0.85rem; color:{MUTED}; font-size:0.9rem;">
                95% CI: {lower_ci * 100:.2f} - {upper_ci * 100:.2f}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(dataset: pd.DataFrame) -> tuple[str, int]:
    """Render the configuration controls."""

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>🐦 Monte Carlo Tweet Optimizer</h2>
                <p>Stress-test tweet drafts with stochastic simulation before you post.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        goal = st.selectbox(
            "Optimization Goal",
            options=list(GOAL_WEIGHTS.keys()),
            index=0,
        )
        iterations = st.slider(
            "Monte Carlo Iterations",
            min_value=500,
            max_value=5000,
            value=3000,
            step=100,
        )

        st.markdown("### Dataset Status")
        if dataset.empty:
            st.markdown(
                '<div class="status-pill missing">Missing dataset · optimizer still available</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-pill loaded">Loaded · {len(dataset):,} sampled tweets ready</div>',
                unsafe_allow_html=True,
            )

    return goal, iterations


def render_optimizer_tab(goal: str, iterations: int, dataset: pd.DataFrame, dataset_path: str) -> None:
    """Render generation, editing, and Monte Carlo optimization in one loop."""

    apply_pending_draft_inputs()

    st.subheader("Generate, Compare, and Refine Tweets")
    st.write(
        "Describe what you want to say, generate draft starters, run the Monte Carlo "
        "simulation, and iterate on the strongest option."
    )

    generation_notice = st.session_state.pop("draft_generation_notice", None)
    if generation_notice:
        st.success(generation_notice)

    draft_count = st.slider(
        "Number of tweet drafts",
        min_value=2,
        max_value=6,
        value=3,
        key="draft_count",
    )

    st.markdown("### Prompt-to-Draft Generator")
    prompt = st.text_area(
        "What do you want to say?",
        height=110,
        placeholder=(
            "Example: announce my new AI newsletter for founders, explain the benefit, "
            "and make the tweet feel practical."
        ),
        key="generator_prompt",
    )

    model_dir = get_saved_model_dir()
    saved_bert_model = saved_model_exists(model_dir)
    train_column, generate_column, auto_run_column = st.columns(3)
    train_clicked = train_column.button(
        "Train BERT Once",
        key="train_bert_model",
        disabled=saved_bert_model,
    )
    generate_clicked = generate_column.button("Generate Drafts", key="generate_drafts")
    auto_run_clicked = auto_run_column.button("Generate + Run", key="generate_and_run")

    if train_clicked:
        if dataset.empty:
            st.warning(
                "BERT training needs the Sentiment140 dataset file in this folder."
            )
        else:
            try:
                model_bundle = resolve_local_model(dataset, dataset_path, force_train=True)
            except RuntimeError as error:
                st.error(str(error))
            else:
                if model_bundle is not None:
                    st.session_state["draft_generation_notice"] = (
                        "BERT model trained once, saved locally, and ready to reuse."
                    )
                    st.rerun()

    model_bundle = resolve_local_model(dataset, dataset_path, force_train=False)
    if model_bundle is not None:
        metric_one, metric_two, metric_three = st.columns(3)
        metric_one.metric("BERT Accuracy", f"{model_bundle.accuracy * 100:.1f}%")
        metric_two.metric("ROC AUC", f"{model_bundle.roc_auc * 100:.1f}%")
        metric_three.metric("Training Sample", f"{model_bundle.sample_size:,}")
        st.caption(
            "Saved BERT model found. The app loads it from disk and reuses it instead of retraining."
        )
    elif dataset.empty:
        st.caption(
            "Prompt generation still works with heuristics, but BERT training "
            "needs the Sentiment140 dataset."
        )
    else:
        st.caption(
            "Train BERT once to save a local model. After that, generated drafts and suggestions will reuse it."
        )

    if generate_clicked or auto_run_clicked:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            st.warning("Add a short prompt describing the tweet you want first.")
        else:
            if model_bundle is None and not dataset.empty:
                try:
                    model_bundle = resolve_local_model(dataset, dataset_path, force_train=True)
                except RuntimeError as error:
                    st.error(str(error))
                    model_bundle = None
            generated_drafts = generate_candidate_tweets(
                cleaned_prompt,
                goal,
                model_bundle=model_bundle,
                limit=draft_count,
            )
            if len(generated_drafts) < 2:
                st.warning(
                    "Could not generate enough distinct drafts yet. Try a more specific prompt."
                )
            else:
                populate_draft_inputs(generated_drafts)
                if auto_run_clicked:
                    run_simulation(goal, iterations, generated_drafts, "Generated drafts")
                    st.session_state["draft_generation_notice"] = (
                        "Generated fresh drafts from your prompt and ran the simulation."
                    )
                else:
                    st.session_state.pop("optimization_results", None)
                    st.session_state["draft_generation_notice"] = (
                        "Generated fresh drafts from your prompt. Review or edit them, "
                        "then run the simulation."
                    )
                st.rerun()

    st.markdown("### Draft Editor")
    with st.form("optimizer_form"):
        drafts = []
        for index in range(draft_count):
            drafts.append(
                st.text_area(
                    f"Tweet Draft {index + 1}",
                    max_chars=280,
                    height=120,
                    placeholder=(
                        "Write a concise tweet with a strong hook, clear value, "
                        "and deliberate hashtag strategy."
                    ),
                    key=f"tweet_input_{index}",
                )
            )
        submitted = st.form_submit_button("Run Simulation", width="stretch")

    if submitted:
        tweets = [draft.strip() for draft in drafts if draft and draft.strip()]
        if len(tweets) < 2:
            st.warning("Please provide at least two complete tweet drafts.")
        else:
            run_simulation(goal, iterations, tweets, "Manual or edited drafts")

    results = st.session_state.get("optimization_results", [])
    if not results:
        st.markdown(
            """
            <div class="info-card">
                <strong>Ready when you are.</strong><br/>
                Generate drafts from a prompt or submit at least two drafts to see results here.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    last_goal = st.session_state.get("last_goal", goal)
    last_iterations = st.session_state.get("last_iterations", iterations)
    if last_goal != goal or last_iterations != iterations:
        st.info(
            "The results below were produced with your previous sidebar settings. "
            "Run the simulation again to apply the current goal or iteration count."
        )

    st.markdown("### Simulation Results")
    st.caption(
        f"Goal: {last_goal} | Iterations: {last_iterations:,} | "
        f"Source: {st.session_state.get('last_simulation_source', 'Manual or edited drafts')}"
    )

    winner = results[0]
    winner_column, chart_column = st.columns([1.1, 1.0], gap="large")
    with winner_column:
        render_winner_card(winner)
        st.code(winner["tweet"], language=None)
        render_copy_button(winner["tweet"])
    with chart_column:
        st.plotly_chart(build_feature_chart(winner), width="stretch")

    st.markdown("### Suggestions for the Top Draft")
    if model_bundle is not None:
        tone_score = predict_positive_probability(model_bundle, winner["tweet"])
        st.caption(f"Saved BERT positive-tone score: {tone_score * 100:.1f}%")

    for suggestion in suggest_improvements(winner["tweet"], goal, model_bundle=model_bundle):
        st.markdown(f"- {suggestion}")

    if st.button("Generate Improved Variants + Rerun", key="improve_and_rerun"):
        refined_drafts = generate_refined_tweets(
            winner["tweet"],
            goal,
            model_bundle=model_bundle,
            limit=draft_count,
        )
        if len(refined_drafts) < 2:
            st.warning(
                "Could not create enough refined variants yet. Edit the winner manually and rerun."
            )
        else:
            populate_draft_inputs(refined_drafts)
            run_simulation(goal, iterations, refined_drafts, "Improved variants")
            st.session_state["draft_generation_notice"] = (
                "Built improved variants from the top draft and reran the simulation."
            )
            st.rerun()

    st.markdown("### Ranked Alternatives")
    for result in results[1:]:
        render_rank_card(result)


def render_explorer_tab(dataset: pd.DataFrame) -> None:
    """Render the Sentiment140 exploration dashboard."""

    st.subheader("Sentiment140 Dataset Explorer")
    if dataset.empty:
        st.markdown(
            """
            <div class="info-card">
                <strong>Dataset unavailable.</strong><br/>
                Place <code>training.1600000.processed.noemoticon.csv</code> in this folder
                to unlock the exploratory analysis tab. The optimizer in Tab 1 still works
                without it.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    metric_one, metric_two, metric_three, metric_four = st.columns(4)
    metric_one.metric("Sample Size", f"{len(dataset):,}")
    metric_two.metric("Avg Tweet Length", f"{dataset['tweet_length'].mean():.1f} chars")
    metric_three.metric(
        "Positive Share",
        f"{(dataset['sentiment_numeric'].mean() * 100):.1f}%",
    )
    metric_four.metric(
        "Emoji Usage",
        f"{(dataset['has_emoji'].mean() * 100):.1f}%",
    )

    first_row_left, first_row_right = st.columns(2, gap="large")
    with first_row_left:
        st.plotly_chart(build_histogram(dataset), width="stretch")
    with first_row_right:
        st.plotly_chart(build_sentiment_pie(dataset), width="stretch")

    second_row_left, second_row_right = st.columns(2, gap="large")
    with second_row_left:
        st.plotly_chart(build_average_word_count_chart(dataset), width="stretch")
    with second_row_right:
        st.plotly_chart(build_hashtag_chart(dataset), width="stretch")

    st.plotly_chart(build_correlation_chart(dataset), width="stretch")


def render_method_tab(iterations: int) -> None:
    """Explain the simulation logic and decision framework."""

    st.subheader("How the Optimizer Works")
    st.write(
        "Monte Carlo simulation treats engagement as a probability distribution rather "
        "than a single deterministic guess. Each draft is rescored thousands of times "
        "with small Gaussian perturbations to reflect the noise of real audience behavior."
    )
    st.plotly_chart(build_flowchart(iterations), width="stretch")

    st.markdown(
        """
        **Confidence intervals** summarize reliability, not certainty. A narrower 95% interval
        means the draft's performance estimate is stable across repeated simulations, while a
        wider interval suggests more uncertainty in how that tweet may land with audiences.
        """
    )

    weight_table = (
        pd.DataFrame(GOAL_WEIGHTS)
        .rename(
            index={
                "hook": "Hook Strength",
                "clarity": "Clarity",
                "emotion": "Emotional Pull",
                "length": "Readability / Length Fit",
                "hashtags": "Hashtag Strategy",
            }
        )
        .T
    )
    st.markdown("### Goal Weighting Matrix")
    st.dataframe(
        weight_table.style.format("{:.2f}"),
        width="stretch",
    )
    st.caption(
        "The readability/length weight combines concise structure with word-level clarity "
        "when the simulation computes final scores."
    )


def main() -> None:
    """Run the Streamlit application."""

    inject_custom_css()

    st.markdown(
        """
        <div class="hero-card">
            <h1>Monte Carlo Tweet Optimizer</h1>
            <p>
                Rank tweet drafts with uncertainty-aware simulation, inspect the feature mix that
                drives each score, and explore Sentiment140 patterns that ground the optimization
                workflow in real Twitter-era language data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_path = get_dataset_path()
    with st.spinner("Loading Sentiment140 sample..."):
        dataset = load_dataset(dataset_path)

    goal, iterations = render_sidebar(dataset)
    optimize_tab, explorer_tab, method_tab = st.tabs(
        ["Optimize Tweets", "Dataset Explorer", "How It Works"]
    )

    with optimize_tab:
        render_optimizer_tab(goal, iterations, dataset, dataset_path)
    with explorer_tab:
        render_explorer_tab(dataset)
    with method_tab:
        render_method_tab(iterations)


if __name__ == "__main__":
    main()
