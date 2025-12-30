import joblib

# -----------------------------
# LOAD SAVED ARTIFACTS
# -----------------------------
model = joblib.load("subject_classification_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")


# -----------------------------
# TEXT PREPROCESSING
# -----------------------------
def clean_sentence(sentence):
    sentence = sentence.lower()
    words = sentence.split()
    words = [w for w in words if len(w) > 3]
    return " ".join(words)


# -----------------------------
# PREDICTION
# -----------------------------
new_sentences = []

print("Enter your sentences. Type 'stop' to finish.")

flag = True

while flag:
    # Take input from the user
    user_input = input("> ")

    # Check if the user wants to stop (case-insensitive)
    if user_input.lower() == 'stop':
        flag = False
    else:
        #Add the input to the list
        new_sentences.append(user_input)

# Clean input text
new_sentences_cleaned = [clean_sentence(s) for s in new_sentences]

# Convert text → vectors using the LOADED vectorizer
X_new = vectorizer.transform(new_sentences_cleaned)

# Predict
predictions = model.predict(X_new)
probabilities = model.predict_proba(X_new)

# Output
print("For all predictions with confidence scores below 0.5 fact check the prediction.\n")

for sentence, pred, prob in zip(new_sentences, predictions, probabilities):
    confidence = max(prob)
    print(f"Sentence: '{sentence}'")
    print(f"Predicted class: {pred}")
    print(f"Confidence: {confidence:.2f}")
    print("-" * 50)
