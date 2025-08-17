# 📊 Stock News Sentiment Analyzer  

This project analyzes stock-related news headlines and predicts their sentiment (Positive, Negative, Neutral) using a fine-tuned **Transformer model**.  
It also fetches **latest financial headlines** from news sources and provides real-time insights.  

---

## 🚀 Features
- Predict sentiment (Positive, Negative, Neutral) from news headlines
- Confidence score for predictions
- Live financial news headlines
- 📱 Streamlit-based interactive UI
- 🌗 Light/Dark mode toggle

---

## 🛠️ Tech Stack
- **Python 3.9+**
- **Streamlit** (for UI)
- **Transformers (HuggingFace)** (for sentiment analysis)
- **BeautifulSoup + Requests** (for scraping news)
- **Plotly** (for interactive visualizations)

---

## 📂 Project Structure
stock-sentiment-analyzer/
├─ app.py
├─ requirements.txt
├─ README.md
├─ .gitignore
├─ .env
|-data_preprocessing.py
|-fin_bert.py
|-inference.py
|-model_training.py
├─ templates/
│  ├─ index.html
│  └─ news.html
└─ static/
   ├─ css/
   │  └─ style.css
   └─ js/
      └─ theme-toggle.js


---

#  Run locally

```bash
# from project root
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env  # or manually create .env
# put your NEWS_API_KEY in .env

python app.py
# open http://127.0.0.1:5000



🎯 Example
Input:
Tesla shares rise as quarterly earnings beat expectations

Output:
Predicted Sentiment: Positive
Confidence: 94.6%

