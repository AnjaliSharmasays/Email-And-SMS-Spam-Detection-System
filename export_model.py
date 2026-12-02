"""
Run this ONCE, locally, inside your existing project folder
(where model.pkl and vectorizer.pkl already live).

It converts your trained scikit-learn TF-IDF vectorizer + Multinomial
Naive Bayes model into a plain JSON file that the browser extension
can load and run entirely in JavaScript -- no server, no API, no cost.

Usage:
    pip install scikit-learn numpy
    python export_model.py

Output:
    model.json   <-- copy this into the extension's folder
"""

import json
import pickle
import numpy as np

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

vocabulary = {word: int(idx) for word, idx in vectorizer.vocabulary_.items()}
idf = vectorizer.idf_                        # per-feature IDF weight

# --- Multinomial Naive Bayes internals ---
classes = [int(c) for c in model.classes_]   # e.g. [0, 1]  (0 = ham, 1 = spam)
class_log_prior = model.class_log_prior_.tolist()
feature_log_prob = model.feature_log_prob_.tolist()  # shape: [n_classes][n_features]

export = {
    "vocabulary": vocabulary,
    "idf": idf.tolist(),
    "classes": classes,
    "class_log_prior": class_log_prior,
    "feature_log_prob": feature_log_prob,
}

with open("model.json", "w") as f:
    json.dump(export, f)

print(f"Exported {len(vocabulary)} vocabulary terms and {len(classes)} classes to model.json")
print("Copy model.json into the spam-shield-extension folder.")
