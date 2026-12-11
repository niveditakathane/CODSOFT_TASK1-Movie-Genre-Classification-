import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
genres=pd.read_csv('movies_genres.csv')
overview=pd.read_csv('movies_overview.csv')
print(genres.head())
print(overview.head())
print(genres.info())
print(overview.info())
print(genres.describe())
print(overview.describe())
print(genres.isnull().sum())
print(overview.isnull().sum())
print(genres.duplicated().sum())
print(overview.duplicated().sum())
print(genres.shape)
print(overview.shape)
print("Genres columns:")
print(genres.columns)

print("\nOverview columns:")
print(overview.columns)
print(genres.dtypes)
print(overview.dtypes)
import ast
# Create genre ID to genre name mapping
genres_dict=dict(zip(genres['id'], genres['name']))
print(genres_dict)

# Convert genre IDs into genre names


import ast

# Convert genre IDs into genre names
def convert_genres(ids):
    ids = ast.literal_eval(ids)
    return [genres_dict[i] for i in ids if i in genres_dict]

overview['genre_names'] = overview['genre_ids'].apply(convert_genres)

print(overview[['title', 'genre_ids', 'genre_names']].head(10))

# Remove rows with missing movie descriptions

overview = overview.dropna(subset=['overview'])

# Reset index
overview = overview.reset_index(drop=True)

print("Dataset shape:", overview.shape)
print(overview[['title', 'overview', 'genre_names']].head())

# Count movies for each genre

from collections import Counter

genre_counts = Counter()

for genres_list in overview['genre_names']:
    genre_counts.update(genres_list)

print(genre_counts)

# Visualize genre distribution

genre_df = pd.DataFrame(
    genre_counts.items(),
    columns=['Genre', 'Count']
)

genre_df = genre_df.sort_values(
    by='Count', ascending=False
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=genre_df,
    x='Genre',
    y='Count'
)

plt.title('Movie Genre Distribution')
plt.xlabel('Movie Genres')
plt.ylabel('Number of Movies')
plt.xticks(rotation=45)
plt.tight_layout()

plt.show()
from sklearn.feature_extraction.text import TfidfVectorizer

# Input features
X = overview['overview']

# Convert text into numerical features
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_tfidf = tfidf.fit_transform(X)

print("TF-IDF shape:", X_tfidf.shape)
from sklearn.preprocessing import MultiLabelBinarizer

# Target labels
y = overview['genre_names']

# Convert genre names into binary values
mlb = MultiLabelBinarizer()
y_encoded = mlb.fit_transform(y)

print("Encoded target shape:", y_encoded.shape)
print("Genres:", mlb.classes_)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y_encoded,
    test_size=0.2,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression

# Create the model
model = OneVsRestClassifier(
    LogisticRegression(max_iter=1000)
)

# Train the model
model.fit(X_train, y_train)

print("Model training completed successfully!")
from sklearn.metrics import classification_report, hamming_loss

# Make predictions
y_pred = model.predict(X_test)

# Classification report
print(classification_report(
    y_test,
    y_pred,
    target_names=mlb.classes_,
    zero_division=0
))

# Calculate Hamming Loss
print("Hamming Loss:", hamming_loss(y_test, y_pred))
from sklearn.metrics import accuracy_score, f1_score

print("Subset Accuracy:", accuracy_score(y_test, y_pred))
print("Micro F1 Score:", f1_score(y_test, y_pred, average='micro'))
print("Macro F1 Score:", f1_score(y_test, y_pred, average='macro'))
new_movie = [
    "A superhero fights against evil villains to save the world."
]

new_movie_tfidf = tfidf.transform(new_movie)

prediction = model.predict(new_movie_tfidf)

predicted_genres = mlb.inverse_transform(prediction)

print("Predicted Genres:", predicted_genres[0])
import joblib

joblib.dump(model, "movie_genre_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
joblib.dump(mlb, "genre_encoder.pkl")

print("Model and supporting files saved successfully!")
import joblib

# Load saved files
model = joblib.load("movie_genre_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
mlb = joblib.load("genre_encoder.pkl")

# Enter movie description
description = input("Enter movie description: ")

# Convert text into numerical features
description_tfidf = tfidf.transform([description])

# Predict genre
prediction = model.predict(description_tfidf)

# Convert numerical labels into genre names
genres = mlb.inverse_transform(prediction)

print("Predicted Movie Genres:", genres[0])