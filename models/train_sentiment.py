"""
Train Sentiment Analysis Model.

Uses the IMDB dataset from HuggingFace datasets.
Pipeline: TF-IDF Vectorizer → LogisticRegression (sklearn baseline).
Also provides a DistilBERT inference pipeline as primary model (no training needed).
Saves the sklearn model as fallback to models/saved/.
"""

import os
import logging

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR = os.path.join(BASE_DIR, "models", "saved")


def load_imdb_data():
    """
    Load IMDB dataset. Tries HuggingFace datasets first,
    falls back to a synthetic dataset.
    """
    try:
        from datasets import load_dataset
        logger.info("Loading IMDB dataset from HuggingFace...")
        dataset = load_dataset("imdb")

        # Shuffle before subsetting — IMDB is sorted by label
        train_ds = dataset["train"].shuffle(seed=42).select(range(5000))
        test_ds = dataset["test"].shuffle(seed=42).select(range(1000))

        train_texts = train_ds["text"]
        train_labels = train_ds["label"]
        test_texts = test_ds["text"]
        test_labels = test_ds["label"]
        logger.info(
            "Loaded %d train, %d test samples",
            len(train_texts), len(test_texts)
        )
        return train_texts, train_labels, test_texts, test_labels

    except Exception as e:
        logger.warning("HuggingFace load failed: %s. Using synthetic data.", e)
        return create_synthetic_sentiment_data()


def create_synthetic_sentiment_data():
    """Create a synthetic sentiment dataset as fallback."""
    positive_texts = [
        "This movie was absolutely fantastic! I loved every minute.",
        "Great film with amazing performances. Highly recommended!",
        "One of the best movies I've ever seen. Truly masterful.",
        "Excellent storyline and brilliant acting. A must watch!",
        "Beautiful cinematography and a moving story. Loved it!",
        "This product exceeded my expectations. Works perfectly!",
        "Amazing quality and fast delivery. Very happy customer.",
        "The best experience I've had. Will definitely come back!",
        "Wonderful service and great attention to detail.",
        "Absolutely love this! Works exactly as described.",
    ] * 200

    negative_texts = [
        "Terrible movie. Worst I've ever seen. Complete waste of time.",
        "Awful acting and a boring plot. Don't waste your money.",
        "This was so bad I walked out of the theater halfway through.",
        "Disappointed by this film. The trailer was misleading.",
        "Poor quality and terrible customer service. Very unhappy.",
        "The worst purchase I've ever made. Returned immediately.",
        "Completely broken on arrival. Don't buy this product.",
        "Horrible experience. The food was cold and tasteless.",
        "Waste of money. This does not work as advertised.",
        "Very disappointing quality. Would not recommend to anyone.",
    ] * 200

    all_texts = positive_texts + negative_texts
    all_labels = [1] * len(positive_texts) + [0] * len(negative_texts)

    # Shuffle
    indices = np.random.RandomState(42).permutation(len(all_texts))
    all_texts = [all_texts[i] for i in indices]
    all_labels = [all_labels[i] for i in indices]

    split = int(0.8 * len(all_texts))
    return (
        all_texts[:split], all_labels[:split],
        all_texts[split:], all_labels[split:]
    )


def train():
    """Train the sentiment analysis sklearn model."""
    logger.info("=" * 60)
    logger.info("SENTIMENT ANALYSIS MODEL TRAINING")
    logger.info("=" * 60)

    train_texts, train_labels, test_texts, test_labels = load_imdb_data()

    # Build sklearn pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=42,
        )),
    ])

    logger.info("Training TF-IDF + LogisticRegression pipeline...")
    pipeline.fit(train_texts, train_labels)

    y_pred = pipeline.predict(test_texts)
    accuracy = accuracy_score(test_labels, y_pred)

    logger.info("Accuracy: %.4f", accuracy)
    logger.info(
        "Classification Report:\n%s",
        classification_report(
            test_labels, y_pred,
            target_names=["negative", "positive"]
        )
    )

    # Save model
    os.makedirs(SAVE_DIR, exist_ok=True)
    model_path = os.path.join(SAVE_DIR, "sentiment_model.pkl")
    joblib.dump(pipeline, model_path)
    logger.info("Model saved to: %s", model_path)

    # Test DistilBERT availability
    logger.info("\nChecking DistilBERT availability...")
    try:
        from transformers import pipeline as hf_pipeline
        sentiment_pipe = hf_pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )
        result = sentiment_pipe("This is a great movie!")
        logger.info(
            "DistilBERT available! Test result: %s", result
        )
        logger.info(
            "API will use DistilBERT as primary, sklearn as fallback."
        )
    except Exception as e:
        logger.warning(
            "DistilBERT not available: %s. API will use sklearn model.", e
        )

    logger.info("\n" + "=" * 60)
    logger.info("Sentiment model training complete!")
    logger.info("=" * 60)

    return pipeline


if __name__ == "__main__":
    train()
