import pandas as pd

# Load VADER-scored news
news_df = pd.read_csv("vader_output.csv", parse_dates=["Date"])

# Download stock data (or load from CSV)
# For testing, let's mock stock data
stock_df = pd.DataFrame({
    "Date": pd.date_range(start="2020-01-01", periods=100, freq="D"),
    "Close": [300 + i for i in range(100)]
})

# Merge on Date
merged_df = pd.merge(news_df, stock_df, on="Date", how="inner")

# Save final merged data
merged_df.to_csv("merged_data.csv", index=False)
print("✅ Merged data saved to merged_data.csv")
