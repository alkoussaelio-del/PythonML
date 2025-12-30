from cProfile import label
from subprocess import call
import csv
import os


RETRAIN_THRESHOLD = 5
DATA_FILE = "ML_retrain.csv"
COUNTER_FILE = "data_counter.txt"


def run_predict():
    call(["python", "predict.py"])


def run_train():
    call(["python", "train_model.py"])


def read_counter():
    if not os.path.exists(COUNTER_FILE):
        return 0
    with open(COUNTER_FILE, "r", encoding="utf-8") as f:
        content = f.read().strip()
        return int(content) if content.isdigit() else 0


def write_counter(value):
    with open(COUNTER_FILE, "w", encoding="utf-8") as f:
        f.write(str(value))


if not os.path.exists("subject_classification_model.pkl"):
    print("No model found. Training initial model...")
    run_train()


user_choice = input("Enter 'predict' to run prediction or 'train' to add training data: ").strip().lower()

if user_choice == "predict":
    run_predict()

elif user_choice == "train":
    print("--- AI Data Collector ---")
    print("Type 'quit' at any time to exit.\n")

    session_counter = 0
    active = True

    try:
        file = open(DATA_FILE, mode="a", newline="", encoding="utf-8")
    except Exception as e:
        print(f"Failed to open file: {e}")
    else:
        with file:
            writer = csv.writer(file)

            if file.tell() == 0:
                writer.writerow(["Sentence", "Label"])

            ALLOWED_LABELS = {"computer_science", "biology", "physics"}

            while active:
                sentence = input("Enter the sentence: ").strip()
                if sentence.lower() == "quit":
                    break

                elif len(sentence.strip()) < 5:
                    print("Sentence too short")
                    continue

                label = input("Enter the label (computer_science, biology, physics): ").strip()

                if label.lower() == "quit":
                    break

                elif label not in ALLOWED_LABELS:
                    print("Invalid label")
                    continue

                writer.writerow([sentence, label])
                session_counter += 1
                print("Data saved!\n")

    persistent_counter = read_counter()
    total = persistent_counter + session_counter

    if total >= RETRAIN_THRESHOLD:
        print(f"\nThreshold reached ({total}). Retraining model...")
        run_train()
        remaining = total - RETRAIN_THRESHOLD
        write_counter(remaining)
    else:
        write_counter(total)

    print(f"Session entries: {session_counter}")
    print(f"Counter stored: {read_counter()}")
    print("Done.")

else:
    print("Invalid choice. Please enter 'predict' or 'train'.")
