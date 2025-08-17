import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.io as pio

# Optional: Set Plotly to export static images (if kaleido is installed)
# pio.kaleido.scope.default_format = "png"

# Load merged data
df = pd.read_csv("merged_data.csv")

# Clean if necessary
df.dropna(subset=['Label', 'vader_score', 'Close'], inplace=True)
df['Label'] = df['Label'].astype(int)
df['Date'] = pd.to_datetime(df['Date'])

# ----------------- MATPLOTLIB / SEABORN -----------------

# Plot 1: Distribution of Sentiment Labels
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Label')
plt.title("Distribution of Stock Movement Labels (0: Fall, 1: Rise)")
plt.xlabel("Label")
plt.ylabel("Count")
plt.xticks([0, 1], ['Fall', 'Rise'])
plt.tight_layout()
plt.savefig("label_distribution.png")
plt.show()

# Plot 2: VADER Sentiment Score vs Label
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x='Label', y='vader_score')
plt.title("VADER Sentiment Score by Stock Movement Label")
plt.xlabel("Label (0 = Fall, 1 = Rise)")
plt.ylabel("VADER Score")
plt.tight_layout()
plt.savefig("vader_vs_label.png")
plt.show()

# Plot 3: Closing Price Trend
df_sorted = df.sort_values('Date')
plt.figure(figsize=(10, 5))
plt.plot(df_sorted['Date'], df_sorted['Close'])
plt.title("Stock Close Price Over Time")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.tight_layout()
plt.savefig("close_price_trend.png")
plt.show()

# ----------------- PLOTLY INTERACTIVE -----------------

# Plotly 1: Label Distribution
fig1 = px.histogram(df, x='Label', title="📊 Distribution of Stock Movement Labels",
                    labels={'Label': 'Stock Movement (0=Fall, 1=Rise)'},
                    category_orders={'Label': [0, 1]})
fig1.update_xaxes(tickvals=[0, 1], ticktext=['Fall', 'Rise'])
fig1.write_html("plotly_label_distribution.html")
fig1.show()

# Plotly 2: VADER Sentiment by Label
fig2 = px.box(df, x='Label', y='vader_score',
              title="🧠 VADER Sentiment Score by Label",
              labels={'Label': 'Stock Movement (0=Fall, 1=Rise)', 'vader_score': 'VADER Score'})
fig2.update_xaxes(tickvals=[0, 1], ticktext=['Fall', 'Rise'])
fig2.write_html("plotly_vader_vs_label.html")
fig2.show()

# Plotly 3: Closing Price Trend
fig3 = px.line(df_sorted, x='Date', y='Close', title="📈 Stock Closing Price Over Time",
               labels={'Date': 'Date', 'Close': 'Close Price'})
fig3.write_html("plotly_close_price_trend.html")
fig3.show()


