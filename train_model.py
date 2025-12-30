from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

def clean_sentence(sentence): #Clean the text data by lowering case and removing short words
    sentence = sentence.lower()
    words = sentence.split()
    words = [w for w in words if len(w) > 3]
    return " ".join(words)

def read_version():
    if not os.path.exists("version_tracker.txt"):
        return 0
    with open("version_tracker.txt", "r") as f:
        return int(f.read().strip())

def write_version(version):
    if not os.path.exists("version_tracker.txt"):
        return 0
    with open("version_tracker.txt", "w") as f:
        f.write(str(version))

def write_log(version, accuracy):
    if not os.path.exists("model_log.txt"):
        return 0
    with open("model_log.txt", "a") as f:
        f.write(f"Version: {version}, Accuracy: {accuracy:.4f}\n")


def train_and_save_model():
    # Load the manual file
    df = pd.read_csv('ML_retrain.csv')

# These will now match original X and y
    X = df['sentence'].tolist()
    y = df['label'].tolist()

    X_cleaned = [clean_sentence(s) for s in X]

    vectorizer = TfidfVectorizer()
    from sklearn.model_selection import train_test_split

    # Split the data into training and testing sets

    X_train, X_test, y_train, y_test = train_test_split(
        X_cleaned,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    #fit transform is different from transform because it learns the vocabulary from the training data and then transforms it into vectors

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vectors, y_train)

    y_pred = model.predict(X_test_vectors)

    accuracy = accuracy_score(y_test, y_pred) #We measure the accuracy because we want to log it along the version of the model

    #print(f"Model accuracy: {accuracy:.2f}")

    current_version = read_version()
    new_version = current_version + 1

    model_filename = f"model_v{new_version}.pkl"

    joblib.dump(vectorizer, f"vectorizer_v{new_version}.pkl")
    joblib.dump(model, model_filename)


    joblib.dump(model, "subject_classification_model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")

    write_version(new_version)
    write_log(new_version, accuracy)

if __name__ == "__main__": #This is a mainguard it protects the file from being run when imported
    train_and_save_model()