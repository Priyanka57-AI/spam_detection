"""Check messages: python predict.py "your message here" """
import sys

import joblib


def main():
    model = joblib.load("model.joblib")
    messages = sys.argv[1:] or [input("Message: ")]
    for message, label in zip(messages, model.predict(messages)):
        print(f"{label.upper()}: {message}")


if __name__ == "__main__":
    main()
