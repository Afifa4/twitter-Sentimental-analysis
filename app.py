from flask import Flask, request, render_template, jsonify
import pickle
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

import nltk
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("stopwords", quiet=True)

from nltk.corpus import wordnet as wn
# force load (safe & cheap)
_ = wn.synsets("example")

from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

# ---------------------------
# Ensure NLTK corpora present (downloads only if missing)
# ---------------------------
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")

# ---------------------------
# LOAD MODEL + VECTORIZER (do NOT save here)
# ---------------------------
model = pickle.load(open("trained_model.sav", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.sav", "rb"))

# ---------------------------
# NLP PREPROCESSING
# ---------------------------
lemmatizer = WordNetLemmatizer()
stop = set(stopwords.words("english"))

negations = {
    "not", "no", "never", "don", "isn", "aren", "couldn", "couldn't",
    "hadn", "hasn", "haven", "mightn", "mustn", "needn", "shan",
    "shouldn", "wasn", "weren", "won", "wouldn"
}
stop = stop - negations

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stop]
    return " ".join(words)

# ---------------------------
# FLASK APP
# ---------------------------
app = Flask(__name__)

@app.route("/", methods=["GET"])
def home_page():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("text", "")
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])

    pred = model.predict(vectorized_text)[0]

    sentiment = "Positive" if pred == 1 else "Negative"
    emoji = "😊" if pred == 1 else "😠"

    return render_template(
        "index.html",
        prediction=sentiment,
        emoji=emoji,
        user_text=text
    )

# Optional JSON API
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    text = data.get("text", "")
    cleaned_text = clean_text(text)
    vectorized_text = vectorizer.transform([cleaned_text])
    pred = model.predict(vectorized_text)[0]
    sentiment = "Positive" if pred == 1 else "Negative"
    return jsonify({"prediction": sentiment})

if __name__ == "__main__":
    app.run(debug=True)
