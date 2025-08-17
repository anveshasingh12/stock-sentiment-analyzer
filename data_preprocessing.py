import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

nltk.download('vader_lexicon')

# Load your news dataset
df = pd.read_csv("all-data.csv", encoding="ISO-8859-1", names=["Label", "News"])

# Clean labels: map to binary (if needed)
df["Label"] = df["Label"].map({"positive": 1, "negative": 0, "neutral": None})

# Drop rows without valid labels
df = df.dropna(subset=["Label"])

# Apply VADER sentiment
sid = SentimentIntensityAnalyzer()
df["vader_score"] = df["News"].apply(lambda text: sid.polarity_scores(str(text))["compound"])

# Add fake Date column (if required for merge)
import random
import datetime

start = datetime.date(2020, 1, 1)
df["Date"] = [start + datetime.timedelta(days=random.randint(0, 365)) for _ in range(len(df))]

# Save output for merging
df.to_csv("vader_output.csv", index=False)
print("✅ Preprocessing complete! Saved to vader_output.csv")
