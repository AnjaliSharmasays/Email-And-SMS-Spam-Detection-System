# 🛡️ Email/SMS Spam Shield

A machine learning web app that classifies SMS and email text as **Spam** or **Not Spam** — and unlike most spam classifiers, it also **explains why**, showing the exact words and patterns that drove the prediction.

Built with **TF-IDF + Multinomial Naive Bayes**, served through an interactive **Streamlit** interface.

![App interface](app_images/01_app_interface.png)

---

## ✨ Features

- **Instant classification** — paste any message and get a Spam / Not Spam verdict with a confidence score
- **Explainable predictions** — instead of a black-box output, the app shows:
  - The top words in *your specific message* that pushed the model toward "spam," pulled directly from the model's own learned probabilities
  - Rule-based red flags (links, phone numbers, money/prize language, urgency wording, excessive capital letters)
  - The exact cleaned/stemmed text the model analyzed, for full transparency
- **One-click examples** — try pre-loaded prize scam, loan scam, and normal-message samples
- **Clean, responsive UI** — dark themed interface built entirely in Streamlit with custom CSS

---

## 🧠 How it works

1. **Text preprocessing** — lowercase → tokenize → remove stopwords & punctuation → stem each word to its root form (e.g. "winning" → "win")
2. **Vectorization** — the cleaned text is converted into numerical features using a **TF-IDF vectorizer** (top 3,000 features)
3. **Classification** — a **Multinomial Naive Bayes** model predicts Spam / Not Spam and outputs a confidence score
4. **Explanation** — the model's own per-word log-probabilities are compared between the spam and ham classes to surface which words in the message most influenced the result, combined with simple regex-based pattern checks

---

## 📊 Model performance

11 algorithms were trained and compared on the same TF-IDF features; results below (sorted by accuracy):

| Algorithm | Accuracy | Precision |
|---|---|---|
| Random Forest | 97.98% | 99.38% |
| SVC | 97.98% | 95.98% |
| Extra Trees | 97.80% | 98.17% |
| **Multinomial Naive Bayes (final model)** | **97.10%** | **96.30%** |
| XGBoost | 97.01% | 96.86% |
| Bagging Classifier | 95.78% | 86.89% |
| Logistic Regression | 95.43% | 92.81% |
| Gradient Boosting | 93.76% | 94.44% |
| K-Nearest Neighbors | 91.56% | 100.00% |
| Decision Tree | 91.48% | 84.13% |
| AdaBoost | 88.84% | 92.42% |

**Multinomial Naive Bayes** was selected as the final model — it's fast, lightweight, works well with sparse TF-IDF text data, and its per-word probability structure is what powers the app's explainability feature.

Trained and evaluated on a cleaned, deduplicated, and category-diversified version of the classic SMS Spam Collection dataset (5,689 messages, ~16% spam).

---

## 🖼️ Screenshots

**Flagging a prize scam:**
![Prize scam example](app_images/02_example_mail_prize_scam.png)

**Correctly identifying a legitimate email:**
![Non-spam email example](app_images/03_nonspam_email.png)

**Flagging a phishing/security-alert scam email:**
![Spam email example](app_images/04_spam_email.png)

---

## 📁 Project structure

```
Email-sms-spam-classifier/
├── app_images/                        # Screenshots used in this README
│   ├── 01_app_interface.png
│   ├── 02_example_mail_prize_scam.png
│   ├── 03_nonspam_email.png
│   └── 04_spam_email.png
├── app.py                             # Streamlit web app
├── EMAIL-SMS-SPAM-DETECTION.ipynb     # Full ML pipeline: EDA, preprocessing, model comparison
├── model.pkl                          # Trained Multinomial Naive Bayes model
├── vectorizer.pkl                     # Fitted TF-IDF vectorizer
├── spam.csv                           # Training dataset
└── README.md
```

---

## 🚀 Running locally

```bash
git clone <your-repo-url>
cd Email-sms-spam-classifier
pip install -r requirements.txt
streamlit run app.py
```

**requirements.txt**
```
streamlit
scikit-learn
nltk
pandas
numpy
```

On first run, the app automatically downloads the required NLTK data (`punkt`, `stopwords`).

---

## 🛠️ Tech stack

- **Python**
- **scikit-learn** — TF-IDF vectorization, Multinomial Naive Bayes
- **NLTK** — tokenization, stopword removal, stemming
- **Streamlit** — web app interface
- **pandas / numpy** — data handling
- **matplotlib / seaborn** — EDA and model comparison visualizations (notebook)

---

## 📓 Notebook contents

`EMAIL-SMS-SPAM-DETECTION.ipynb` walks through the full pipeline:
1. Data cleaning (deduplication, column cleanup, label encoding)
2. Exploratory data analysis (class distribution, message length, word clouds)
3. Text preprocessing pipeline
4. TF-IDF feature extraction
5. Training and comparing 11 classification algorithms
6. Model selection and evaluation
7. Exporting the final model and vectorizer for deployment

---

## 📌 Notes

- This is trained on English-language SMS/email text; performance on other languages isn't evaluated.
- The explanation feature relies on Naive Bayes' `feature_log_prob_` attribute, so it's specific to this model family.
