import pickle
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# Load dataset
df = pd.read_csv("data/final_dataset.csv")
X = df["text"]
y = df["label"]

# Shared TF-IDF
tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

# 🔹 1️⃣ Linear SVM (main classifier)
svm_pipeline = Pipeline([
    ("tfidf", tfidf),
    ("clf", LinearSVC())
])

# 🔹 2️⃣ Logistic Regression (confidence only)
lr_pipeline = Pipeline([
    ("tfidf", tfidf),
    ("clf", LogisticRegression(max_iter=1000))
])

print("Training Linear SVM...")
svm_pipeline.fit(X, y)

print("Training Logistic Regression...")
lr_pipeline.fit(X, y)

# Save both
with open("models/svm_model.pkl", "wb") as f:
    pickle.dump(svm_pipeline, f)

with open("models/lr_model.pkl", "wb") as f:
    pickle.dump(lr_pipeline, f)

print("✅ Both models saved successfully")
