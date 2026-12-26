# Spam Detector

Classifies SMS messages as **spam** or **ham** using TF-IDF features and scikit-learn.
It compares Naive Bayes, Logistic Regression and Linear SVM with 5-fold cross-validation,
then tests the best one on held-out data.

## Run

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py
python predict.py "You won a free prize, call now"
```

`train.py` downloads the SMS Spam Collection on first run.

## Results (Linear SVM, 1,035 test messages, duplicates removed)

| Metric (spam class) | Score |
|---|---|
| Precision | 0.952 |
| Recall | 0.908 |
| F1 | 0.930 |

## Limitations

The data is older English SMS, so Hinglish messages and newer scams may be missed.

## Data

SMS Spam Collection (Almeida and Hidalgo), UCI Machine Learning Repository.
