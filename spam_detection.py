# Email Spam Detection - Model Training

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pickle


def normalize_text(text: str) -> str:
    """Basic normalization for SMS: lowercasing, remove urls, numbers, punctuation,
    and expand a few common SMS shortcuts to help the model generalize.
    This is intentionally small & fast for retraining quickly.
    """
    text = str(text)
    text = text.lower()
    # replace urls and emails
    text = re.sub(r'http[s]?://\S+|www\.\S+', ' url ', text)
    text = re.sub(r'\S+@\S+', ' email ', text)
    # keep OTP token as a word but normalize common separators
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # common SMS shorthand -> expansion
    replacements = {
        r'\bu\b': ' you ',
        r'\br\b': ' are ',
        r'\bur\b': ' your ',
        r'\bmsg\b': ' message ',
        r'\bpls\b': ' please ',
        r'\bplz\b': ' please ',
        r'\bwon\b': ' win ',
    }
    for pat, rep in replacements.items():
        text = re.sub(pat, rep, text)

    return text

# Load dataset
df = pd.read_csv("spam.csv", encoding='ISO-8859-1')

# Prepare data
df = df[['v1', 'v2']].rename(columns={'v1': 'label', 'v2': 'message'})
df['is_spam'] = df['label'].map({'spam': 1, 'ham': 0})

# simple cleaning: dropna and keep message text
df = df.dropna(subset=['message'])

# Normalize messages before vectorization
df['message_clean'] = df['message'].apply(normalize_text)

# Split data (stratify to keep class balance)
X_train, X_test, y_train, y_test = train_test_split(
    df['message_clean'], df['is_spam'], test_size=0.25, random_state=42, stratify=df['is_spam']
)

# Create and train model using TF-IDF + Logistic Regression
model = Pipeline([
    ('vectorizer', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000))
])

model.fit(X_train, y_train)

# Evaluate
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)
train_acc = accuracy_score(y_train, train_pred)
test_acc = accuracy_score(y_test, test_pred)
train_prec = precision_score(y_train, train_pred, zero_division=0)
test_prec = precision_score(y_test, test_pred, zero_division=0)
train_rec = recall_score(y_train, train_pred, zero_division=0)
test_rec = recall_score(y_test, test_pred, zero_division=0)

print(f"Training Accuracy: {train_acc*100:.2f}% | Precision: {train_prec:.2f} | Recall: {train_rec:.2f}")
print(f"Testing  Accuracy: {test_acc*100:.2f}% | Precision: {test_prec:.2f} | Recall: {test_rec:.2f}")

# Save model
with open('spam_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved as 'spam_model.pkl'")