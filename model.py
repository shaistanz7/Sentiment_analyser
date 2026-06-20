import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# Training data
reviews = [
    ("This movie was absolutely fantastic and amazing", "positive"),
    ("I loved every minute of this film", "positive"),
    ("Outstanding performance by all the actors", "positive"),
    ("One of the best movies I have ever seen", "positive"),
    ("Brilliant storytelling and beautiful cinematography", "positive"),
    ("A masterpiece of modern cinema", "positive"),
    ("Heartwarming and deeply moving story", "positive"),
    ("Incredible special effects and great plot", "positive"),
    ("The acting was superb and the story was gripping", "positive"),
    ("A wonderful film that keeps you engaged throughout", "positive"),
    ("Highly recommend this to everyone", "positive"),
    ("A feel good movie with great performances", "positive"),
    ("Thoroughly enjoyed every scene of this movie", "positive"),
    ("This was a delightful and entertaining watch", "positive"),
    ("Powerful and emotional journey from start to finish", "positive"),
    ("Engaging plot with excellent character development", "positive"),
    ("A stunning visual experience with a great story", "positive"),
    ("The director did an amazing job with this film", "positive"),
    ("Loved the chemistry between the lead actors", "positive"),
    ("A timeless classic that everyone should watch", "positive"),
    ("This movie was terrible and boring", "negative"),
    ("Complete waste of time and money", "negative"),
    ("Worst film I have seen in years", "negative"),
    ("Awful acting and a nonsensical plot", "negative"),
    ("I fell asleep halfway through this disaster", "negative"),
    ("Painfully slow and utterly disappointing", "negative"),
    ("The story made no sense whatsoever", "negative"),
    ("Poor direction and horrible screenplay", "negative"),
    ("I want my two hours back after watching this", "negative"),
    ("Absolutely dreadful from beginning to end", "negative"),
    ("Nothing worked in this movie at all", "negative"),
    ("A complete mess with no redeeming qualities", "negative"),
    ("Boring predictable and badly acted throughout", "negative"),
    ("Do not waste your time watching this film", "negative"),
    ("One of the most disappointing movies ever made", "negative"),
    ("Terrible plot holes and unconvincing performances", "negative"),
    ("A cinematic disaster from start to finish", "negative"),
    ("The worst script I have ever encountered", "negative"),
    ("Completely unwatchable and painfully dull", "negative"),
    ("Zero character development and a weak storyline", "negative"),
]

# Prepare data
df = pd.DataFrame(reviews, columns=["review", "sentiment"])
X = df["review"]
y = df["sentiment"]

# Vectorize text — train on ALL data
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# Train model on ALL data
model = LogisticRegression()
model.fit(X_vec, y)

# Evaluate on training data
predictions = model.predict(X_vec)
accuracy = accuracy_score(y, predictions)
print(f"Model Accuracy: {accuracy * 100:.1f}%")

# Save model and vectorizer
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Model saved successfully!")