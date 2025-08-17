from flask import Flask, render_template, request, jsonify
import requests

# 🔹 FinBERT Imports
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

app = Flask(__name__)

# 🔹 Load FinBERT Model
tokenizer = AutoTokenizer.from_pretrained("yiyanghkust/finbert-tone")
model = AutoModelForSequenceClassification.from_pretrained("yiyanghkust/finbert-tone")
labels = ["neutral", "positive", "negative"]

# 🔹 Sentiment Prediction Function
def predict_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred].item()
        sentiment = labels[pred]
        return sentiment.capitalize(), round(confidence * 100, 2), probs[0].tolist()

# 🔹 Home Route (GET index.html)
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# 🔹 Predict Sentiment from Form (POST /predict)
@app.route("/predict", methods=["POST"])
def predict():
    try:
        user_input = request.form.get("user_input")
        if not user_input:
            return render_template("index.html", error="❌ No text received")

        sentiment, confidence, _ = predict_sentiment(user_input)
        return render_template("index.html", prediction=sentiment, confidence=confidence)

    except Exception as e:
        return render_template("index.html", error=f"⚠️ Error: {str(e)}")

# 🔹 Fetch News Headlines (GET /news)
NEWS_API_KEY = "0c60517c8d4f44e89508f69321d37b62"

@app.route("/news")
def fetch_news():
    url = f"https://newsapi.org/v2/top-headlines?category=business&language=en&apiKey={NEWS_API_KEY}"
    try:
        response = requests.get(url)
        articles = response.json().get("articles", [])[:10]
        headlines = [a["title"] for a in articles if a.get("title")]
        return render_template("news.html", headlines=headlines)
    except Exception as e:
        return render_template("news.html", headlines=[], error=f"News fetch error: {str(e)}")

# 🔹 Predict Sentiment from Headline (news.html)
@app.route("/predict_from_headline", methods=["POST"])
def predict_from_headline():
    text = request.form.get("headline_text")
    if text:
        sentiment, confidence, _ = predict_sentiment(text)
        return jsonify({"sentiment": sentiment, "confidence": confidence})
    return jsonify({"error": "No text received"})

# 🔹 Run the app
if __name__ == "__main__":
    app.run(debug=True)


