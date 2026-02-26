"""
Train Spam Detection Model.

Uses the SMS Spam Collection dataset from UCI.
Pipeline: TF-IDF Vectorizer → MultinomialNB / LogisticRegression (keeps best).
Saves the best model and vectorizer to models/saved/.
"""

import os
import re
import string
import logging
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
SAVE_DIR = os.path.join(BASE_DIR, "models", "saved")


def download_dataset():
    """Download the SMS Spam Collection dataset if not already present."""
    os.makedirs(DATA_DIR, exist_ok=True)
    csv_path = os.path.join(DATA_DIR, "spam.csv")

    if os.path.exists(csv_path):
        logger.info("Dataset already exists at %s", csv_path)
        return csv_path

    # Try to download from UCI
    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
    zip_path = os.path.join(DATA_DIR, "sms_spam.zip")

    try:
        logger.info("Downloading SMS Spam Collection from UCI...")
        urllib.request.urlretrieve(url, zip_path)

        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(DATA_DIR)

        # The extracted file is typically SMSSpamCollection (tab-separated)
        tsv_path = os.path.join(DATA_DIR, "SMSSpamCollection")
        if os.path.exists(tsv_path):
            df = pd.read_csv(
                tsv_path, sep="\t", header=None, names=["label", "text"]
            )
            df.to_csv(csv_path, index=False)
            logger.info("Dataset saved to %s", csv_path)
        else:
            raise FileNotFoundError("Extracted file not found")

        # Cleanup
        if os.path.exists(zip_path):
            os.remove(zip_path)

        return csv_path

    except Exception as e:
        logger.warning("Download failed: %s. Creating synthetic dataset.", e)
        return create_synthetic_dataset(csv_path)


def create_synthetic_dataset(csv_path):
    """Create a synthetic spam dataset as fallback."""
    spam_texts = [
        "WINNER!! You have been selected for a $1000 prize!",
        "Free entry to win $10000! Text WIN to 12345",
        "Congratulations! You've won a free iPhone! Click here",
        "URGENT: Your account needs verification. Click link NOW",
        "You've been selected for a cash prize! Call 0800 123",
        "Win a brand new car! Text CAR to 88888",
        "FREE ringtone! Reply YES to get your free tone",
        "Claim your prize now! You are the lucky winner",
        "Get rich quick! Investment opportunity of a lifetime",
        "Special promotion: Buy 1 get 3 free! Limited time only",
    ] * 50

    ham_texts = [
        "Hey, are you coming to the party tonight?",
        "Just finished my homework. Want to grab lunch?",
        "Thanks for the birthday wishes!",
        "Can you pick up some groceries on your way home?",
        "Meeting scheduled for 3pm tomorrow. See you there.",
        "Happy anniversary! Love you so much.",
        "Running late, will be there in 10 minutes",
        "Did you see the game last night? Amazing finish!",
        "Let me know when you're free to talk",
        "See you at the coffee shop at noon",
    ] * 200

    df = pd.DataFrame({
        "label": ["spam"] * len(spam_texts) + ["ham"] * len(ham_texts),
        "text": spam_texts + ham_texts,
    })
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    logger.info("Created synthetic dataset at %s with %d samples", csv_path, len(df))
    return csv_path


def preprocess_text(text):
    """Clean text: lowercase, remove punctuation and digits."""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train():
    """Train and evaluate spam detection models."""
    logger.info("=" * 60)
    logger.info("SPAM DETECTION MODEL TRAINING")
    logger.info("=" * 60)

    # Load data
    csv_path = download_dataset()
    df = pd.read_csv(csv_path)

    # Handle different column name formats
    if "v1" in df.columns and "v2" in df.columns:
        df = df.rename(columns={"v1": "label", "v2": "text"})

    # Drop rows with missing text
    df = df.dropna(subset=["text"])
    logger.info("Dataset shape: %s", df.shape)
    logger.info("Label distribution:\n%s", df["label"].value_counts())

    # Encode labels
    df["label_encoded"] = (df["label"] == "spam").astype(int)

    # Preprocess
    df["text_clean"] = df["text"].apply(preprocess_text)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df["text_clean"], df["label_encoded"],
        test_size=0.2, random_state=42, stratify=df["label_encoded"]
    )

    logger.info("Train size: %d, Test size: %d", len(X_train), len(X_test))

    # Define models
    models = {
        "MultinomialNB": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000, ngram_range=(1, 2),
                stop_words="english"
            )),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
        "LogisticRegression": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=10000, ngram_range=(1, 2),
                stop_words="english"
            )),
            ("clf", LogisticRegression(
                max_iter=1000, C=1.0, random_state=42
            )),
        ]),
    }

    best_model = None
    best_name = None
    best_score = 0

    for name, pipeline in models.items():
        logger.info("\n--- Training %s ---", name)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        logger.info("Accuracy: %.4f", accuracy)
        logger.info("Classification Report:\n%s",
                     classification_report(y_test, y_pred,
                                           target_names=["ham", "spam"]))
        logger.info("Confusion Matrix:\n%s", confusion_matrix(y_test, y_pred))

        if accuracy > best_score:
            best_score = accuracy
            best_model = pipeline
            best_name = name

    # Save best model
    os.makedirs(SAVE_DIR, exist_ok=True)
    model_path = os.path.join(SAVE_DIR, "spam_model.pkl")
    vectorizer_path = os.path.join(SAVE_DIR, "spam_vectorizer.pkl")

    # Save the full pipeline as the model
    joblib.dump(best_model, model_path)

    # Also save the vectorizer separately for inspection
    joblib.dump(best_model.named_steps["tfidf"], vectorizer_path)

    logger.info("\n" + "=" * 60)
    logger.info("Best Model: %s (Accuracy: %.4f)", best_name, best_score)
    logger.info("Model saved to: %s", model_path)
    logger.info("Vectorizer saved to: %s", vectorizer_path)
    logger.info("=" * 60)

    return best_model


if __name__ == "__main__":
    train()
