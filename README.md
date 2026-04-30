# 📊 Social Media Sentiment Analysis Dashboard

## 🚀 Overview

This project is a Machine Learning-powered dashboard that analyzes social media text and classifies it into **positive, negative, or neutral sentiment**.

It simulates how companies monitor customer feedback, brand reputation, and user opinions in real time.

---

## 🎯 Problem Statement

Companies receive massive amounts of user feedback on social media. Manually analyzing this data is impossible.

This project automates sentiment detection using NLP and Machine Learning.

---

## 💡 Features

* Real-time sentiment prediction
* CSV bulk analysis
* Data visualization (Pie & Bar charts)
* Confusion Matrix evaluation
* Downloadable results
* Clean UI using Streamlit

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* NLP (NLTK)
* TF-IDF Vectorization
* Logistic Regression
* Matplotlib & Seaborn
* Streamlit Dashboard

---

## 🧠 Workflow

```
Text Data → Cleaning → TF-IDF → ML Model → Prediction → Dashboard
```

---

## 📁 Project Structure

```
app/            → Streamlit dashboard
src/            → ML pipeline
models/         → Saved model & vectorizer
data/           → Dataset
outputs/        → Results & reports
images/         → Screenshots
```

---

## ⚙️ Installation

```bash
git clone https://github.com/shwetasingh199/Social-Media-Sentiment-Analysis-Dashboard
cd "C:\Users\shwet\Social-Media-Sentiment-Analysis"

pip install -r requirements.txt
```

---

## ▶️ Run the Project

### Train model:

```bash
python src/train.py
```

### Launch dashboard:

```bash
streamlit run app/app.py
```

---

## 📊 Results

### Accuracy:

* ~80–90% (depends on dataset)

### Visual Outputs:

* Sentiment Distribution
* Confusion Matrix
* Classification Report

---

## 📸 Screenshots

### Dashboard

![dashboard(2)](images/dashboard(2).png)

### CSV_uploading

![CSV_uploading](images/uploading_csv.png)

### sentiment_distribution

![sentiment_distribution](images/sentiment_distribution.png)

### sentiment_count

![sentiment_count](images/sentiment_count.png)

### sentiment

![sentiment](images/sentiment.png)

### Confusion Matrix

![Confusion](images/confusion_matrix.png)

---

## 🎓 Learning Outcomes

* NLP preprocessing
* Feature engineering (TF-IDF)
* ML model training
* Model evaluation
* Dashboard deployment

---

## 👩‍💻 Author

Shweta Singh

---

## ⭐ If you like this project, give it a star!
