# src/data_collection.py

import os
import re
import pandas as pd
import nltk

# Tweepy is optional if you use fallback mode
try:
    import tweepy
    TWEEPY_AVAILABLE = True
except ImportError:
    TWEEPY_AVAILABLE = False

# -----------------------------
# 🔽 NLTK SETUP
# -----------------------------
nltk.download('stopwords')
from nltk.corpus import stopwords
STOPWORDS = set(stopwords.words('english'))

# -----------------------------
# 🧹 TEXT CLEANING FUNCTION
# -----------------------------
def clean_text(text: str) -> str:
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove mentions (@user) and hashtags (#tag -> tag)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)

    # Remove non-letters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    tokens = [w for w in text.split() if w not in STOPWORDS]

    return " ".join(tokens)


# -----------------------------
# 📡 TWITTER COLLECTION (API)
# -----------------------------
def collect_with_twitter_api(
    bearer_token: str,
    query: str,
    max_results: int = 50
) -> pd.DataFrame:
    if not TWEEPY_AVAILABLE:
        raise ImportError("tweepy is not installed. Run: pip install tweepy")

    client = tweepy.Client(bearer_token=bearer_token)

    response = client.search_recent_tweets(
        query=query,
        max_results=max_results,
        tweet_fields=["text"]
    )

    rows = []
    if response.data:
        for t in response.data:
            raw = t.text
            cleaned = clean_text(raw)
            rows.append({
                "original_text": raw,
                "cleaned_text": cleaned
            })

    return pd.DataFrame(rows)


# -----------------------------
# 🔁 FALLBACK (NO API)
# -----------------------------
def collect_with_fallback() -> pd.DataFrame:
    fake_tweets = [
        "AI is amazing! https://ai.com",
        "Worst customer service ever 😡",
        "Machine learning is okay, nothing special",
        "Loved the new update! #awesome",
        "This app crashes again and again!!!",
        "Great experience, very smooth 👍",
        "Not bad, could be better",
        "I hate the latest patch @company",
        "Fantastic product, highly recommend",
        "Terrible UI design..."
    ]

    rows = []
    for t in fake_tweets:
        rows.append({
            "original_text": t,
            "cleaned_text": clean_text(t)
        })

    return pd.DataFrame(rows)


# -----------------------------
# 💾 SAVE FUNCTION
# -----------------------------
def save_data(df: pd.DataFrame):
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Save raw
    df[['original_text']].to_csv("data/raw/tweets_raw.csv", index=False)

    # Save cleaned
    df.to_csv("data/processed/tweets_cleaned.csv", index=False)

    print("✅ Saved:")
    print(" - data/raw/tweets_raw.csv")
    print(" - data/processed/tweets_cleaned.csv")


# -----------------------------
# 🚀 MAIN EXECUTION
# -----------------------------
if __name__ == "__main__":

    # 🔑 Replace with your token (or leave empty to use fallback)
    BEARER_TOKEN = ""  # <-- paste your token here

    QUERY = "AI OR Machine Learning OR Data Science -is:retweet lang:en"

    try:
        if BEARER_TOKEN:
            print("📡 Collecting from Twitter API...")
            df = collect_with_twitter_api(
                bearer_token=BEARER_TOKEN,
                query=QUERY,
                max_results=50
            )
        else:
            print("⚠️ No API token found. Using fallback dataset...")
            df = collect_with_fallback()

        if df.empty:
            print("⚠️ No tweets found. Try a different query.")
        else:
            save_data(df)
            print("\nSample:")
            print(df.head())

    except Exception as e:
        print(f"❌ Error: {e}")
        print("👉 Switching to fallback dataset...")
        df = collect_with_fallback()
        save_data(df)