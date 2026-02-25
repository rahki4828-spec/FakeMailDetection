import pandas as pd
import nltk
import string
import re

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

nltk.download("stopwords")

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("dataset.csv")

# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    words = text.split()
    words = [w for w in words if w not in stopwords.words("english")]
    return " ".join(words)

data["text"] = data["text"].apply(clean_text)
data["label"] = data["label"].map({"spam": 1, "ham": 0})

# -----------------------------
# Vectorization
# -----------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data["text"])
y = data["label"]

# -----------------------------
# Train Model
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# -----------------------------
# Email ID Checks
# -----------------------------
def is_valid_email(email):
    pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    return re.fullmatch(pattern, email.strip()) is not None

def is_suspicious_email(email):
    spam_keywords = ["free", "win", "offer", "lottery", "money", "prize"]
    username, domain = email.lower().split("@")

    # Rule 1: spam keywords
    for word in spam_keywords:
        if word in username:
            return True

    # Rule 2: too many digits
    digit_count = sum(char.isdigit() for char in username)
    if digit_count >= 5:
        return True

    # Rule 3: strange domain length
    if len(domain) > 25:
        return True

    return False

# -----------------------------
# Evaluation
# -----------------------------
print("\n--- Email Evaluation System ---")
user_input = input("Enter email text: ")

# CASE 1: Email ID
if is_valid_email(user_input):
    if is_suspicious_email(user_input):
        print("Result: SUSPICIOUS EMAIL ID ⚠️")
        print("Reason: Pattern resembles common spam accounts")
    else:
        print("Result: VALID EMAIL ID ✅")

# CASE 2: Email Content
else:
    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])
    probs = model.predict_proba(vector)[0]

    spam_prob = probs[1] * 100
    legit_prob = probs[0] * 100

    if spam_prob > legit_prob:
        print("Result: SPAM EMAIL CONTENT ❌")
    else:
        print("Result: LEGITIMATE EMAIL CONTENT ✅")

    print(f"Confidence → Spam: {spam_prob:.2f}% | Legit: {legit_prob:.2f}%")