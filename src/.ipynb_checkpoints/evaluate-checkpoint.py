# src/evaluate.py

import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score


def evaluate_and_save(model, X_test, y_test):
    os.makedirs("outputs/figures", exist_ok=True)

    # Predictions
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Accuracy: {acc:.2f}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    # Save image
    plt.savefig("outputs/figures/confusion_matrix.png")
    plt.close()

    print("📊 Confusion matrix saved in outputs/figures/")

    # Save accuracy to file
    with open("outputs/reports/metrics.txt", "w") as f:
        f.write(f"Accuracy: {acc:.4f}")

    return acc