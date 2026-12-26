"""Train a spam detector on the SMS Spam Collection dataset."""
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
DATA = Path("data/sms.tsv")


def load_data():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, DATA)
    df = pd.read_csv(DATA, sep="\t", names=["label", "text"], quoting=3)
    # Remove duplicates so the same message can't be in both train and test
    return df.drop_duplicates(subset="text")


def build(model):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("model", model),
    ])


def main():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.label, test_size=0.2, stratify=df.label, random_state=42
    )

    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(class_weight="balanced", C=10, max_iter=1000),
        "Linear SVM": LinearSVC(class_weight="balanced"),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name, model in models.items():
        scores[name] = cross_val_score(
            build(model), X_train, y_train, cv=cv, scoring="f1_macro"
        ).mean()
        print(f"{name}: CV macro F1 = {scores[name]:.3f}")

    best = max(scores, key=scores.get)
    pipeline = build(models[best]).fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    print(f"\nBest model: {best}\n")
    print(classification_report(y_test, pred, digits=3))
    print("Confusion matrix (rows = actual, columns = predicted; ham, spam):")
    print(confusion_matrix(y_test, pred, labels=["ham", "spam"]))

    joblib.dump(pipeline, "model.joblib")
    print("\nSaved model.joblib")


if __name__ == "__main__":
    main()
