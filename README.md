# Student Score Predictor

Predicts a student's exam score from 19 factors such as study hours, attendance and sleep, using linear regression.

| Metric (20% test set) | Result |
|---|---|
| R² | 0.77 |
| Mean squared error | 3.26 |

## How it works

1. Fill missing categories with the most common value.
2. Scale the 6 numeric columns and one-hot encode the 13 categorical ones.
3. Train a linear regression on 80% of 6,607 student records and test it on the rest.

## Run it

```
pip install pandas scikit-learn
cd StudentScorePredictor
python main.py
```

`StudentScorePredictor.ipynb` shows each step with its output.

Built with Python, pandas and scikit-learn.
