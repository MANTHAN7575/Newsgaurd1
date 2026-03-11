import pickle
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

# Load data
fake = pd.read_csv("data/fake.csv")
real = pd.read_csv("data/real.csv")

fake["label"] = "FAKE"
real["label"] = "REAL"

df = pd.concat([fake, real]).sample(frac=1, random_state=42)

X = df["text"]
y = df["label"]

# 🔹 Linear SVM (prediction)
svm_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)),
    ("clf", LinearSVC())
])
svm_pipeline.fit(X, y)

# 🔹 Logistic Regression (confidence)
lr_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)),
    ("clf", LogisticRegression(max_iter=1000))
])
lr_pipeline.fit(X, y)

# Save models
with open("models/svm_model.pkl", "wb") as f:
    pickle.dump(svm_pipeline, f)

with open("models/lr_model.pkl", "wb") as f:
    pickle.dump(lr_pipeline, f)

print("✅ SVM + Logistic Regression models saved")
