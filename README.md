# Tweet Optimizer

## Overview

Tweet Optimizer is a Streamlit-based application for drafting, comparing, and iterating on tweet-style social posts. It combines three different ideas into one workflow:

- A saved local BERT sentiment model for lightweight text understanding and tone scoring
- A rule-based feature extractor for communication quality signals such as hook strength, clarity, readability, emotion, and hashtag discipline
- A Monte Carlo simulation engine that stress-tests candidate drafts under noisy engagement assumptions

The result is a project that feels practical from both a product and engineering perspective:

- You can describe what you want to say in plain language
- The app generates candidate drafts
- It ranks those drafts under simulated uncertainty
- It explains why one option beats another
- It suggests refinements and lets you rerun the workflow

All application code lives under [`tweet_optimizer/`](./tweet_optimizer).

## What This Project Is

This repository is best understood as a hybrid optimization system rather than a pure generative AI project.

It is:

- A local-first Streamlit analytics and content-iteration app
- A saved-BERT sentiment/tone scoring project
- A Monte Carlo ranking and explainability project
- A portfolio-ready example of modular Python architecture

It is not:

- A fine-tuned large language model for open-ended tweet generation
- A social API automation tool
- A production-grade social scheduler or analytics platform

## Core Capabilities

- Generate tweet candidates from a natural-language prompt
- Fine-tune BERT once and reuse the saved model across future sessions
- Score generated drafts for positive-tone probability using the saved BERT artifact
- Rank multiple drafts using Monte Carlo simulation
- Show feature-level reasoning for the winning draft
- Provide revision suggestions for the top result
- Generate improved variants and rerun the simulation
- Explore Sentiment140-derived tweet statistics through charts

## High-Level Architecture

```text
User Prompt / Manual Drafts
        |
        v
Streamlit UI (app.py)
        |
        +--> BERT Model Loader / Trainer (tweet_model.py)
        |         |
        |         +--> Saved model artifact: artifacts/bert_sentiment/
        |         +--> HF cache redirected to: artifacts/hf_cache/
        |
        +--> Candidate Draft Generation (tweet_model.py)
        |
        +--> Feature Extraction (scorer.py)
        |
        +--> Monte Carlo Ranking Engine (monte_carlo.py)
        |
        +--> Result Rendering, Suggestions, and Rerun Flow (app.py)
        |
        +--> Dataset Explorer (data_loader.py + app.py charts)
```

## Repository Layout

```text
twitter/
|-- README.md
|-- project_documentation.txt
`-- tweet_optimizer/
    |-- app.py
    |-- data_loader.py
    |-- monte_carlo.py
    |-- README.md
    |-- requirements.txt
    |-- scorer.py
    |-- training.1600000.processed.noemoticon.csv
    |-- tweet_model.py
    `-- artifacts/
        |-- bert_sentiment/
        `-- hf_cache/
```

## Module Responsibilities

### `tweet_optimizer/app.py`

The Streamlit application entrypoint and orchestration layer.

Responsibilities:

- Page layout and custom CSS
- Sidebar controls for optimization goal and iteration count
- Prompt input and draft editor
- Loading the saved BERT model
- Triggering one-time BERT training if the model is missing
- Running Monte Carlo comparisons
- Rendering cards, charts, suggestions, and rerun actions
- Managing Streamlit session state safely

### `tweet_optimizer/tweet_model.py`

The local language-model support layer.

Responsibilities:

- Define the base BERT checkpoint
- Redirect Hugging Face cache into the project folder
- Fine-tune BERT on Sentiment140 once
- Save the model and metadata to disk
- Reload the saved model in later sessions
- Score text for positive-tone probability
- Generate candidate drafts from prompts
- Suggest improvements for winning drafts
- Generate refined variants for a second optimization pass

### `tweet_optimizer/scorer.py`

The rule-based feature extraction layer.

Responsibilities:

- Compute hook strength
- Compute clarity based on tweet length
- Compute emotional pull from keywords, emoji, and punctuation
- Compute hashtag strategy quality
- Compute readability from word structure and call-to-action patterns

### `tweet_optimizer/monte_carlo.py`

The stochastic ranking engine.

Responsibilities:

- Apply goal-specific feature weights
- Add Gaussian noise to extracted features across repeated trials
- Estimate average score, variance, and confidence interval
- Rank drafts by simulated expected performance

### `tweet_optimizer/data_loader.py`

The dataset preparation layer.

Responsibilities:

- Load the Sentiment140 CSV
- Normalize and sample the dataset
- Build derived fields for the explorer tab
- Support the BERT training pipeline with `text` and `sentiment_numeric`

## End-to-End User Flow

### Flow 1: Open the App

1. Streamlit launches `app.py`
2. The Sentiment140 CSV is loaded if present
3. The app checks whether a saved BERT model already exists
4. If it exists, the model is reused instead of retrained

### Flow 2: Generate Drafts

1. The user enters a prompt in natural language
2. The app uses prompt-cleaning and heuristic draft templates
3. Generated candidates are ranked using the saved BERT tone score plus lightweight lexical scoring
4. Drafts are queued into the editor for the next rerun

### Flow 3: Run Monte Carlo

1. The user submits two to six drafts
2. Each draft is converted into five normalized feature scores
3. Gaussian noise is injected across many iterations
4. Weighted scores are averaged
5. Confidence intervals are computed
6. Drafts are ranked and displayed

### Flow 4: Improve and Rerun

1. The app generates suggestions for the top-ranked draft
2. It can build revised variants automatically
3. Those variants are queued into the editor safely
4. The Monte Carlo engine reruns on the improved set

## BERT Model Design

The project uses a compact BERT checkpoint by default:

- Base model: `google/bert_uncased_L-2_H-128_A-2`
- Task: Binary sequence classification
- Labels: Negative (`0`) and Positive (`1`)
- Training sample size: `6000`
- Train/test split: `80/20`
- Max token length: `96`
- Epochs: `1`
- Batch size: `16`

The saved model metadata currently records:

- Accuracy: `65.58%`
- ROC AUC: `71.41%`
- Sample size: `6000`

You can inspect the saved metadata in [`tweet_optimizer/artifacts/bert_sentiment/metadata.json`](./tweet_optimizer/artifacts/bert_sentiment/metadata.json).

### Important BERT Note

BERT is not the final Monte Carlo scoring engine.

BERT is used for:

- Positive-tone probability scoring
- Ranking generated candidate drafts before they reach the Monte Carlo stage
- Supporting improvement suggestions

Monte Carlo ranking still depends on the rule-based feature extractor in `scorer.py`.

## Monte Carlo Design

Each draft receives five base feature scores:

- Hook Strength
- Clarity
- Emotional Pull
- Readability
- Hashtag Strategy

For every simulation iteration:

1. The features are extracted
2. Each feature receives Gaussian noise with mean `0` and standard deviation `0.1`
3. Values are clipped into the `0.0` to `1.0` range
4. Goal-specific weights are applied
5. A weighted score is stored

After all iterations:

- Mean score is calculated
- Standard deviation is calculated
- A 95 percent confidence interval is estimated
- Drafts are sorted descending by mean score

## Optimization Goals

The app supports four ranking modes:

- `Maximize Engagement`
- `Grow Followers`
- `Promote Brand`
- `Go Viral`

Each goal changes the feature-weight profile in the Monte Carlo engine, which means the same draft can rank differently depending on the selected objective.

## Dataset

The project uses the Sentiment140 dataset file:

- Filename: `training.1600000.processed.noemoticon.csv`
- Expected location: `tweet_optimizer/training.1600000.processed.noemoticon.csv`

The loader:

- Reads the CSV using Latin-1 encoding
- Assigns columns `target, ids, date, flag, user, text`
- Maps `0 -> Negative` and `4 -> Positive`
- Samples up to `50,000` rows for interactive use

The BERT trainer then further samples up to `6,000` rows for a lightweight local fine-tune.

## Setup

### 1. Open the project folder

```powershell
cd tweet_optimizer
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Run the app

```powershell
streamlit run app.py
```

## Runtime Behavior

If the saved BERT artifact already exists, the app will:

- Load the saved model from disk
- Reuse the saved tokenizer and weights
- Avoid retraining

If the saved model is missing, the app can:

- Train BERT once
- Save it under `tweet_optimizer/artifacts/bert_sentiment/`
- Reuse it in future runs

## Testing the App

### Prompt-Based Testing

Example prompt:

```text
I am launching a new website for startup founders that brings together AI tools, business templates, fundraising resources, and practical guides in one place. I want the tweet to sound clear, useful, and confident, and I want people to check out the site and share it.
```

Use:

- `Generate Drafts` to fill the editor
- `Generate + Run` to fill the editor and immediately simulate results

### Manual Draft Testing

Set the draft count to `2` through `6`, paste your own tweet options, and click `Run Simulation`.

### Improvement Loop Testing

After results appear:

1. Read the top-draft suggestions
2. Click `Generate Improved Variants + Rerun`
3. Compare whether the new winner improves

## Artifacts

### `tweet_optimizer/artifacts/bert_sentiment/`

Contains the persisted model:

- `config.json`
- `metadata.json`
- `model.safetensors`
- tokenizer files

### `tweet_optimizer/artifacts/hf_cache/`

Contains the redirected Hugging Face cache so the project does not depend on a global user cache path.

## Troubleshooting

### `missing ScriptRunContext`

You are likely running:

```powershell
python app.py
```

Instead of:

```powershell
streamlit run app.py
```

### Streamlit widget session-state errors

The app already includes a queued draft-input pattern to avoid modifying widget state after instantiation. If you see a similar error again, restart the app and rerun the action.

### Raw HTML showing inside ranked cards

That issue was caused by multiline HTML chip rendering and has been fixed by flattening the badge HTML.

### BERT not loading

Check:

- `torch`, `transformers`, and `safetensors` are installed
- the saved artifact exists in `artifacts/bert_sentiment/`
- the project virtual environment is active

## Known Limitations

- Generated drafts are template-guided, not LLM-native
- BERT is used for tone scoring, not free-form generation
- Monte Carlo scoring is still heuristic-based
- Sentiment140 is an older Twitter-era corpus and does not perfectly represent current X/Twitter writing styles
- Saved model metrics are acceptable for local guidance but not production-grade brand-risk evaluation

## Future Improvements

- Replace template generation with a real LLM-backed drafting layer
- Blend BERT probabilities into the Monte Carlo final score directly
- Add explicit retrain controls from the UI
- Support custom datasets uploaded by the user
- Store experiment history across sessions
- Add unit tests and scripted regression checks

## Documentation

For a deeper engineering write-up, see:

- [`project_documentation.txt`](./project_documentation.txt)
- [`tweet_optimizer/README.md`](./tweet_optimizer/README.md)

## License / Usage

No explicit license file is currently included in this repository. If you plan to publish or distribute the project, add a proper license and dataset usage notes first.
"# twitter" 
