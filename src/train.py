# src/train.py

import os
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from preprocess import clean_text
# -----------------------------
# 📂 LOAD DATA (KAGGLE VERSION)
# -----------------------------
def load_data(path="data/external/twitter_dataset.csv"):
    import os
    import pandas as pd
    from preprocess import clean_text   # ✅ FIXED IMPORT

    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Please download dataset from Kaggle.")

    df = pd.read_csv(path)

    print("✅ Dataset loaded successfully")

    # Balance dataset
    min_count = df["sentiment"].value_counts().min()

    df = df.groupby("sentiment").apply(lambda x: x.sample(min_count)).reset_index(drop=True)

    # -----------------------------
    # 🧹 HANDLE COLUMN NAMES
    # -----------------------------
    if "text" not in df.columns:
        if "tweet" in df.columns:
            df.rename(columns={"tweet": "text"}, inplace=True)
        elif "content" in df.columns:
            df.rename(columns={"content": "text"}, inplace=True)
        else:
            raise ValueError("❌ No text column found in dataset")

    if "sentiment" not in df.columns:
        raise ValueError("❌ No sentiment column found in dataset")

    # -----------------------------
    # 🧹 CLEAN TEXT
    # -----------------------------
    df["cleaned_text"] = df["text"].apply(clean_text)

    # -----------------------------
    # 🔄 HANDLE NUMERIC LABELS
    # -----------------------------
    if df["sentiment"].dtype != "object":
        df["sentiment"] = df["sentiment"].replace({
            0: "negative",
            4: "positive"
        })

    # -----------------------------
    # 🧽 DROP NULLS
    # -----------------------------
    df = df.dropna(subset=["cleaned_text", "sentiment"])

    print("\n📊 Class Distribution:")
    print(df["sentiment"].value_counts()) 
    # -----------------------------
    # ⚖️ BALANCE DATASET
    # -----------------------------
    min_count = df["sentiment"].value_counts().min()

    df = df.groupby("sentiment").apply(
        lambda x: x.sample(min_count, random_state=42)
    ).reset_index(drop=True)

    print("\n⚖️ Balanced Class Distribution:")
    print(df["sentiment"].value_counts())


    return df


# -----------------------------
# 🔧 PREPARE FEATURES
# -----------------------------
def prepare_features(df):
    X = df["cleaned_text"]
    y = df["sentiment"]

    vectorizer = TfidfVectorizer(max_features=5000)

    X_tfidf = vectorizer.fit_transform(X)

    return X_tfidf, y, vectorizer

def train_model(X, y):
    model = LogisticRegression(max_iter=200, class_weight='balanced')
    model.fit(X, y)
    return model

# -----------------------------
# -----------------------------
# 📊 ADVANCED MODEL EVALUATION
# -----------------------------
def evaluate_model(model, X_test, y_test):
    import os
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        classification_report,
        confusion_matrix
    )

    # Create folders
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/reports", exist_ok=True)

    # Predictions
    y_pred = model.predict(X_test)

    # -----------------------------
    # 📈 METRICS
    # -----------------------------
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("\n📊 Model Evaluation")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    # -----------------------------
    # 📋 CLASSIFICATION REPORT
    # -----------------------------
    report = classification_report(y_test, y_pred)
    print("\n📋 Classification Report:\n", report)

    # Save report
    with open("outputs/reports/classification_report.txt", "w") as f:
        f.write(report)

    # -----------------------------
    # 🔢 CONFUSION MATRIX
    # -----------------------------
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig("outputs/figures/confusion_matrix.png")
    plt.close()

    print("📊 Confusion matrix saved!")

    # -----------------------------
    # 📊 METRICS SUMMARY CSV
    # -----------------------------
    metrics_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
        "Value": [acc, precision, recall, f1]
    })

    metrics_df.to_csv("outputs/reports/metrics.csv", index=False)

    # -----------------------------
    # 📥 SAVE PREDICTIONS
    # -----------------------------
    pred_df = pd.DataFrame({
        "Actual": y_test,
        "Predicted": y_pred
    })

    pred_df.to_csv("outputs/predictions.csv", index=False)

    print("📁 All evaluation results saved in /outputs")

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# -----------------------------
# 💾 SAVE MODEL
# -----------------------------
def save_artifacts(model, vectorizer):
    os.makedirs("models", exist_ok=True)

    with open("models/sentiment_model.pkl", "wb") as f:
        pickle.dump(model, f)

    with open("models/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("\n✅ Model and vectorizer saved in /models")


# -----------------------------
# 🚀 MAIN PIPELINE
# -----------------------------
def main():
    print("📥 Loading data...")
    df = load_data()

    print("🔧 Preparing features...")
    X, y, vectorizer = prepare_features(df)

    print("✂️ Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("🤖 Training model...")
    model = train_model(X_train, y_train)

    print("📊 Evaluating model...")
    evaluate_model(model, X_test, y_test)

    print("💾 Saving model...")
    save_artifacts(model, vectorizer)


if __name__ == "__main__":
    main()