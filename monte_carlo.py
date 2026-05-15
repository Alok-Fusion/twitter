"""Monte Carlo optimization engine for tweet ranking."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from scorer import extract_features


GOAL_WEIGHTS = {
    "Maximize Engagement": {
        "hook": 0.35,
        "clarity": 0.20,
        "emotion": 0.25,
        "length": 0.10,
        "hashtags": 0.10,
    },
    "Grow Followers": {
        "hook": 0.20,
        "clarity": 0.30,
        "emotion": 0.20,
        "length": 0.15,
        "hashtags": 0.15,
    },
    "Promote Brand": {
        "hook": 0.20,
        "clarity": 0.35,
        "emotion": 0.15,
        "length": 0.20,
        "hashtags": 0.10,
    },
    "Go Viral": {
        "hook": 0.40,
        "clarity": 0.15,
        "emotion": 0.30,
        "length": 0.05,
        "hashtags": 0.10,
    },
}

WEIGHT_TO_FEATURE = {
    "hook": "hook_strength",
    "clarity": "clarity",
    "emotion": "emotional_pull",
    "length": "readability",
    "hashtags": "hashtag_score",
}

FEATURE_ORDER = [
    "hook_strength",
    "clarity",
    "emotional_pull",
    "readability",
    "hashtag_score",
]


class MonteCarloOptimizer:
    """Run stochastic scoring simulations across tweet drafts."""

    def __init__(self, goal: str, iterations: int) -> None:
        if goal not in GOAL_WEIGHTS:
            raise ValueError(f"Unsupported goal: {goal}")
        if iterations < 1:
            raise ValueError("Iterations must be a positive integer.")

        self.goal = goal
        self.iterations = int(iterations)
        self.weights = GOAL_WEIGHTS[goal]

    def run(self, tweets: List[str]) -> List[Dict[str, object]]:
        """Simulate engagement outcomes and rank tweets by mean score."""

        results: List[Dict[str, object]] = []

        for tweet in tweets:
            iteration_scores = []
            feature_totals = {feature: 0.0 for feature in FEATURE_ORDER}

            for _ in range(self.iterations):
                features = extract_features(tweet)
                noisy_features = {}

                for feature_name, value in features.items():
                    noisy_value = np.clip(value + np.random.normal(0, 0.1), 0.0, 1.0)
                    noisy_features[feature_name] = float(noisy_value)
                    feature_totals[feature_name] += float(noisy_value)

                weighted_score = sum(
                    noisy_features[WEIGHT_TO_FEATURE[weight_name]] * weight_value
                    for weight_name, weight_value in self.weights.items()
                )
                iteration_scores.append(weighted_score)

            mean_score = float(np.mean(iteration_scores))
            std_dev = float(np.std(iteration_scores, ddof=0))
            margin_of_error = 1.96 * std_dev / np.sqrt(self.iterations)
            average_feature_scores = {
                feature_name: feature_totals[feature_name] / self.iterations
                for feature_name in FEATURE_ORDER
            }

            results.append(
                {
                    "tweet": tweet,
                    "mean_score": mean_score,
                    "std_dev": std_dev,
                    "confidence_interval": (
                        float(mean_score - margin_of_error),
                        float(mean_score + margin_of_error),
                    ),
                    "feature_scores": average_feature_scores,
                }
            )

        ranked_results = sorted(
            results, key=lambda result: result["mean_score"], reverse=True
        )
        for index, result in enumerate(ranked_results, start=1):
            result["rank"] = index

        return ranked_results
