
import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')


df = pd.read_csv("/home/snehal/Downloads/IMDB_Sentiment/IMDB Dataset.csv")

print(df.head())

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<.*?>", "", text)  # remove HTML
    text = re.sub(r"[^a-zA-Z]", " ", text)  # keep letters only
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

df['review'] = df['review'].apply(clean_text)


df['sentiment'] = df['sentiment'].map({'positive': 1, 'negative': 0})

X_train, X_test, y_train, y_test = train_test_split(
    df['review'],
    df['sentiment'],
    test_size=0.2,
    random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression()

model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# save the model :

pickle.dump(model, open("sentiment_model.pkl", "wb"))
pickle.dump(vectorizer, open("tfidf_vectorizer.pkl", "wb"))

print("Model and vectorizer saved!")


# 10. PREDICTION FUNCTION
def predict_sentiment(text):
    # Clean text
    text = clean_text(text)

    # Load vectorizer + model
    vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))
    model = pickle.load(open("sentiment_model.pkl", "rb"))

    # Transform
    text_vec = vectorizer.transform([text])

    # Predict
    prediction = model.predict(text_vec)[0]

    return "Positive" if prediction == 1 else "Negative"

# 11. TEST WITH CUSTOM INPUT
sample = "It was good movie!"
print("Prediction:", predict_sentiment(sample))