import re
import string

import nltk
import pickle
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# ----------------------------------------------------------------------------
# Setup
# ----------------------------------------------------------------------------
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

ps = PorterStemmer()
STOPWORDS = set(stopwords.words('english'))

st.set_page_config(page_title="Email and Sms Spam Detection System", page_icon="🛡️", layout="centered")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at top left, #1e1b4b 0%, #0f0f1a 45%, #0a0a12 100%);
    }
    .hero {
        text-align: center;
        padding: 1.6rem 1rem 0.4rem 1rem;
    }
    .hero h1 {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #a78bfa, #f472b6, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero p {
        color: #a1a1aa;
        font-size: 0.95rem;
    }
    .stTextArea textarea {
        border-radius: 14px !important;
        border: 1px solid #3f3f5f !important;
        background-color: #17172a !important;
        color: #f4f4f5 !important;
        font-size: 1rem !important;
    }
    div.stButton > button {
        border-radius: 12px;
        font-weight: 600;
        padding: 0.55rem 0;
        border: none;
        transition: transform 0.15s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
    }
    .result-card {
        border-radius: 18px;
        padding: 1.3rem 1.6rem;
        margin-top: 1.2rem;
        font-size: 1.6rem;
        font-weight: 800;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .result-card span.conf {
        font-size: 1rem;
        font-weight: 600;
        opacity: 0.85;
    }
    .spam-card {
        background: linear-gradient(135deg, #7f1d1d, #450a0a);
        color: #fecaca;
        border: 1px solid #ef4444;
    }
    .ham-card {
        background: linear-gradient(135deg, #064e3b, #022c22);
        color: #a7f3d0;
        border: 1px solid #10b981;
    }
    .reason-box {
        background-color: #17172a;
        border: 1px solid #2e2e45;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-top: 0.8rem;
    }
    .chip {
        display: inline-block;
        background: #3730a3;
        color: #e0e7ff;
        border-radius: 999px;
        padding: 0.25rem 0.7rem;
        margin: 0.15rem;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .flag-row {
        color: #fca5a5;
        font-size: 0.95rem;
        margin: 0.25rem 0;
    }
    .ok-row {
        color: #86efac;
        font-size: 0.95rem;
    }
    .footer {
        text-align: center;
        color: #52525b;
        font-size: 0.8rem;
        margin-top: 2.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Load model + vectorizer
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
    return tfidf, model

tfidf, model = load_artifacts()


# ----------------------------------------------------------------------------
# Text preprocessing
# ----------------------------------------------------------------------------
def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t.isalnum()]
    tokens = [t for t in tokens if t not in STOPWORDS and t not in string.punctuation]
    tokens = [ps.stem(t) for t in tokens]
    return " ".join(tokens)


# ----------------------------------------------------------------------------
# Explainability helpers
# ----------------------------------------------------------------------------
def get_top_signal_words(transformed_text, tfidf, model, top_n=6):
    """Rank the words actually in this message by how strongly they push the
    Naive Bayes prediction toward spam, using the model's own log-probabilities."""
    if not hasattr(model, "feature_log_prob_"):
        return []

    vocab = tfidf.vocabulary_
    classes = list(model.classes_)
    if 1 not in classes or 0 not in classes:
        return []
    spam_idx = classes.index(1)
    ham_idx = classes.index(0)

    seen = set()
    scored = []
    for word in transformed_text.split():
        if word in vocab and word not in seen:
            seen.add(word)
            col = vocab[word]
            diff = model.feature_log_prob_[spam_idx][col] - model.feature_log_prob_[ham_idx][col]
            scored.append((word, diff))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [w for w, d in scored if d > 0][:top_n]


RULE_CHECKS = [
    ("Contains a link or website", re.compile(r'(https?://|www\.|\b[a-z0-9-]+\.(co|com|net|org|uk)\b)', re.I)),
    ("Contains a phone number / long digit string", re.compile(r'\b\d{5,}\b')),
    ("Mentions money, cash or a prize", re.compile(r'(£|\$|€|\bcash\b|\bprize\b|\bwon\b|\bwin\b|\bcompensation\b)', re.I)),
    ("Urgent call-to-action wording", re.compile(r'\b(now|urgent|immediately|hurry|claim|reply|stop|verify|opt out)\b', re.I)),
    ("\"Free\" / \"congratulations\" style offer language", re.compile(r'\b(free|congratulations|winner|selected|entitled|approved)\b', re.I)),
    ("Unusual amount of CAPITAL LETTERS", re.compile(r'[A-Z]{4,}')),
]


def get_rule_flags(raw_text):
    return [label for label, pattern in RULE_CHECKS if pattern.search(raw_text)]


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🛡️ Email and Sms Spam Shield</h1>
    <p>Paste any SMS or email text below and see not just the verdict, but the reasoning behind it.</p>
</div>
""", unsafe_allow_html=True)

if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""


def clear_input():
    st.session_state.sms_input = ""


def fill_example(text):
    st.session_state.sms_input = text


with st.expander("Try an example message"):
    ex_col1, ex_col2 = st.columns(2)
    with ex_col1:
        st.button(
            "Prize scam",
            on_click=fill_example,
            args=("Congratulations! You have won £1000 cash. Call this number now to claim your prize.",),
            use_container_width=True,
        )
        st.button(
            "Loan/PPI scam",
            on_click=fill_example,
            args=("You could be entitled up to £3,160 in compensation from mis-sold PPI. Reply PPI for info or STOP to opt out.",),
            use_container_width=True,
        )
    with ex_col2:
        st.button(
            " Normal message",
            on_click=fill_example,
            args=("I am free today, lets go out for a movie. What do you say?",),
            use_container_width=True,
        )
        st.button(
            "Normal message",
            on_click=fill_example,
            args=("Did you see the match? It was insane",),
            use_container_width=True,
        )

st.text_area(
    "Enter the message",
    key="sms_input",
    height=140,
    placeholder="e.g. Congratulations! You've been selected to win a free prize, call now to claim...",
)

col1, col2 = st.columns([3, 1])
with col1:
    predict_clicked = st.button("🔍 Analyze Message", use_container_width=True, type="primary")
with col2:
    st.button("Clear", use_container_width=True, on_click=clear_input)

if predict_clicked:
    raw_text = st.session_state.sms_input

    if not raw_text.strip():
        st.warning("Type or paste a message first.")
    else:
        transformed_sms = transform_text(raw_text)
        vector_input = tfidf.transform([transformed_sms])

        result = model.predict(vector_input)[0]
        proba = model.predict_proba(vector_input)[0]
        spam_conf = proba[1] * 100
        ham_conf = proba[0] * 100

        # ---- verdict card ----
        if result == 1:
            st.markdown(
                f"""<div class="result-card spam-card">
                        🚨 SPAM <span class="conf">{spam_conf:.1f}% confidence</span>
                    </div>""",
                unsafe_allow_html=True,
            )
            st.progress(int(spam_conf))
        else:
            st.markdown(
                f"""<div class="result-card ham-card">
                        ✅ NOT SPAM <span class="conf">{ham_conf:.1f}% confidence</span>
                    </div>""",
                unsafe_allow_html=True,
            )
            st.progress(int(ham_conf))

        st.caption(f"Spam likelihood: {spam_conf:.1f}%  •  Not-spam likelihood: {ham_conf:.1f}%")

        # ---- why we think this ----
        st.markdown("#### 🕵️ Why we think this")

        top_words = get_top_signal_words(transformed_sms, tfidf, model)
        rule_flags = get_rule_flags(raw_text)

        reason_html = "<div class='reason-box'>"

        if result == 1:
            if top_words:
                chips = "".join(f"<span class='chip'>{w}</span>" for w in top_words)
                reason_html += f"<p><b>Top spam-signal words the model picked up on:</b></p><p>{chips}</p>"
            if rule_flags:
                reason_html += "<p><b>Suspicious patterns detected:</b></p>"
                for flag in rule_flags:
                    reason_html += f"<div class='flag-row'>⚠️ {flag}</div>"
            if not top_words and not rule_flags:
                reason_html += "<p>The overall word pattern in this message statistically resembles spam messages the model was trained on.</p>"
        else:
            reason_html += "<div class='ok-row'>✅ No strong spam-signal words or suspicious patterns detected.</div>"
            if rule_flags:
                reason_html += "<p style='margin-top:0.6rem;'><b>Minor patterns present, but outweighed by normal message signals:</b></p>"
                for flag in rule_flags:
                    reason_html += f"<div class='flag-row'>• {flag}</div>"

        reason_html += "</div>"
        st.markdown(reason_html, unsafe_allow_html=True)

        with st.expander("See the cleaned text the model actually analyzed"):
            st.code(transformed_sms or "(nothing left after cleaning)")

st.markdown(f"<div class='footer'>Built with TF-IDF + {type(model).__name__}</div>", unsafe_allow_html=True)