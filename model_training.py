import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from sklearn.metrics import accuracy_score

# 🔹 Load data
df = pd.read_csv("merged_data.csv")
print("Columns:", df.columns)  # Debugging
df.dropna(subset=['News', 'Label'], inplace=True)

# 🔹 Ensure Label is integer
df['Label'] = df['Label'].astype(int)

# 🔹 Optional: Balance dataset (downsample majority class)
df_majority = df[df['Label'] == 1]
df_minority = df[df['Label'] == 0]
df_majority_downsampled = resample(df_majority,
                                   replace=False,
                                   n_samples=len(df_minority),
                                   random_state=42)

df_balanced = pd.concat([df_majority_downsampled, df_minority])

# 🔹 Clean text function
def clean_text(text):
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    return text.lower()

df_balanced['News'] = df_balanced['News'].apply(clean_text)

# 🔹 Split data
X = df_balanced['News']
y = df_balanced['Label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🔹 Build pipeline
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression(solver='liblinear'))
])

# 🔹 Grid Search
param_grid = {
    'tfidf__ngram_range': [(1,1), (1,2)],
    'clf__C': [0.1, 1, 10]
}
grid = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)

# 🔹 Evaluate
y_pred = grid.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.4f}")

# 🔹 Save model
joblib.dump(grid, 'sentiment_model.pkl')
print("✅ Model saved to sentiment_model.pkl")

