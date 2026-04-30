# src/preprocess.py

import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (runs once)
nltk.download('stopwords')

# Load stopwords
STOPWORDS = set(stopwords.words('english'))


def clean_text(text):
    """
    Clean input text by:
    - Lowercasing
    - Removing URLs
    - Removing mentions and hashtags
    - Removing special characters
    - Removing stopwords
    """

    # Convert to string (important if NaN values exist)
    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove mentions (@user)
    text = re.sub(r'@\w+', '', text)

    # Remove hashtags symbol (# but keep word)
    text = re.sub(r'#', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in STOPWORDS]

    return " ".join(words)