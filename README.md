# Credit Card Fraud Detection

Trains three models (logistic regression, decision tree, random forest) to flag fraudulent card transactions.

## Results

- **Precision**: of the transactions the model flagged, how many were really fraud.
- **Recall**: of all the real fraud, how much the model caught.

The script trains on 70% of the data and tests on the other 30%: 85,443 transactions, 148 of them fraud (0.17%, the same rate as the full dataset).

| Model | Precision | Recall | Fraud caught | False alarms |
|---|---|---|---|---|
| Logistic regression | 71.5% | 69.6% | 103 of 148 | 41 |
| Decision tree | 91.0% | 75.0% | 111 of 148 | 11 |
| Random forest | **95.7%** | **75.7%** | 112 of 148 | 5 |

With only 148 frauds in the test set, results depend on which transactions land in it. Over 4 other random splits, the random forest averaged 94.2% precision (range 92% to 97%) and 78.9% recall (range 70% to 84%).

### Why all legitimate transactions are used for training

An earlier version trained on only 4 legitimate transactions per fraud. That catches more fraud but raises far more false alarms. Random forest, averaged over the same 4 splits:

| Trained on | Precision | Recall | False alarms |
|---|---|---|---|
| 4 legitimate per fraud | 27.6% | 87.8% | 346 |
| All legitimate transactions | 94.2% | 78.9% | 7 |

The multi-split averages came from a separate check that is not part of this repository.

Measured with Python 3.13, scikit-learn 1.10.0, pandas 3.1.2 and numpy 2.6.0. Other versions may give slightly different numbers.

## Running it

The dataset is not in this repository. Download it (about 150 MB) into the project folder:

```bash
curl -O https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

```bash
python credit_card_fraud_detection.py
```
