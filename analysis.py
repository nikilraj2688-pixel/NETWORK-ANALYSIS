from pymongo import MongoClient
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
from collections import Counter

# -------------------------------
# Step 1: Connect to MongoDB
# -------------------------------
client = MongoClient("mongodb://localhost:27017/")
db = client["reviewsDB"]
collection = db["reviews"]

# -------------------------------
# Step 2: Insert Sample Data (only once)
# -------------------------------
if collection.count_documents({}) == 0:
    data = [
        {"user": "Rahul", "review": "Product is very good and useful", "rating": 5},
        {"user": "Anita", "review": "Bad quality not satisfied", "rating": 2},
        {"user": "Karan", "review": "Average performance okay", "rating": 3},
        {"user": "Priya", "review": "Excellent product loved it", "rating": 5},
        {"user": "Arun", "review": "Worst experience very bad", "rating": 1}
    ]
    collection.insert_many(data)

# -------------------------------
# Step 3: Fetch Data
# -------------------------------
df = pd.DataFrame(list(collection.find()))

# -------------------------------
# Step 4: Sentiment Analysis
# -------------------------------
def get_sentiment(text):
    return TextBlob(text).sentiment.polarity

df["Sentiment"] = df["review"].apply(get_sentiment)

# Classify sentiment
df["SentimentType"] = df["Sentiment"].apply(
    lambda x: "Positive" if x > 0 else "Negative" if x < 0 else "Neutral"
)

print("\nDataset:\n", df)

# -------------------------------
# Step 5: DATA VISUALIZATION
# -------------------------------

# 1. Bar Chart
plt.figure()
df["SentimentType"].value_counts().plot(kind='bar')
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment Type")
plt.ylabel("Count")

# 2. Pie Chart
plt.figure()
df["SentimentType"].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title("Sentiment Percentage")
plt.ylabel("")

# 3. Histogram (Ratings)
plt.figure()
plt.hist(df["rating"], bins=5)
plt.title("Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Frequency")

# 4. Scatter Plot
plt.figure()
plt.scatter(df["rating"], df["Sentiment"])
plt.title("Rating vs Sentiment")
plt.xlabel("Rating")
plt.ylabel("Sentiment Score")

# 5. Box Plot
plt.figure()
plt.boxplot(df["rating"])
plt.title("Rating Box Plot")

# 6. Word Frequency
all_words = " ".join(df["review"]).lower().split()
word_counts = Counter(all_words)
top_words = dict(word_counts.most_common(10))

plt.figure()
plt.bar(top_words.keys(), top_words.values())
plt.title("Top Words")
plt.xticks(rotation=45)

# 7. Heatmap
plt.figure()
corr = df[["rating", "Sentiment"]].corr()
plt.imshow(corr)
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Correlation Heatmap")

# 8. Line Graph (Review Growth)
df["Index"] = range(1, len(df)+1)

plt.figure()
plt.plot(df["Index"])
plt.title("Review Growth")
plt.xlabel("Index")
plt.ylabel("Total Reviews")

# Show all graphs
plt.show()

print("\nAnalysis Completed Successfully!")