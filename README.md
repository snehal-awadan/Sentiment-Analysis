# Sentiment-Analysis:

# 🎬 IMDb Sentiment Analysis (From Scratch)

## 📌 Overview

This project builds a **Sentiment Analysis model from scratch** using the IMDb dataset.
The model predicts whether a movie review is **Positive or Negative** based only on the input text.

🚀 No pretrained models (like BERT/GPT) are used — everything is implemented from the ground up:

* Data loading
* Text preprocessing
* Feature extraction (TF-IDF)
* Model training
* Evaluation
* Real-time prediction

---

## 🧠 Problem Statement

Given a movie review, classify it as:

* Positive 
* Negative 

---

## ⚙️ Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK

---

## 📂 Project Structure

```
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── main.py
└── README.md
```

---

## 🔄 Workflow / Pipeline

```
Text Input
   ↓
Text Cleaning (lowercase, remove HTML, stopwords)
   ↓
Train-Test Split
   ↓
TF-IDF Vectorization
   ↓
Model Training (Logistic Regression)
   ↓
Evaluation (Accuracy, Precision, Recall)
   ↓
Save Model + Vectorizer
   ↓
Prediction
```

---

## 🧹 Data Preprocessing

* Lowercasing text
* Removing HTML tags
* Removing special characters
* Stopword removal
* Tokenization

---

## 🔢 Feature Engineering

Used **TF-IDF (Term Frequency - Inverse Document Frequency)** to convert text into numerical vectors.

---

## 🤖 Model

* Algorithm: Logistic Regression
* Trained from scratch (no pretrained embeddings/models)

---

## 📊 Evaluation

* Accuracy: 85.15%
* Metrics used:

  * Precision
  * Recall
  * F1 Score

---

## 💾 Model Saving

* Model saved using `pickle`
* Files:

  * `sentiment_model.pkl`
  * `tfidf_vectorizer.pkl`

---

## Dataset:
Link : https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

## 🔮 Prediction Example

```python
predict_sentiment("This movie was amazing!")
# Output: Positive
```
---

## ⚠️ Important Notes

* This project does NOT use pretrained models.
* All learning is done using IMDb dataset only.
* Vectorizer must be loaded along with the model during inference.

---

## 💡 Future Improvements

* Add Neutral sentiment class
* Use Deep Learning (LSTM)
* Build a Web App (Flask/Streamlit)
* Try pretrained models (BERT)

---

## 🙌 Acknowledgements

* IMDb Dataset (Kaggle)
---
