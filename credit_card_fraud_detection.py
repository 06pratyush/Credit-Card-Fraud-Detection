import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve

# Loading dataset
df = pd.read_csv("creditcard.csv")

# Display basic information
print("Dataset shape:", df.shape)
print(df.head())


# Check for missing values
print(df.isnull().sum().any())

# Basic statistics
print(df.describe())

# Check distribution of target variable
sns.countplot(x='Class', data=df)
plt.title('Distribution of Legitimate (0) vs Fraudulent (1) Transactions')
plt.show()

# Percentage of fraudulent transactions
fraud_percent = (df['Class'].sum() / len(df)) * 100
print(f"Fraudulent transactions percentage: {fraud_percent:.4f}%")


# Separate legitimate and fraudulent transactions
legit = df[df.Class == 0]
fraud = df[df.Class == 1]

# Undersample legitimate transactions
legit_sample = legit.sample(n=len(fraud)*4, random_state=42)  # 4x fraud samples

balanced_df = pd.concat([legit_sample, fraud], axis=0)

print("Before balancing:", df.Class.value_counts())
print("After balancing:", balanced_df.Class.value_counts())

sns.countplot(x='Class', data=balanced_df)
plt.title('Balanced Dataset')
plt.show()


# Features and target
X = balanced_df.drop('Class', axis=1)
y = balanced_df['Class']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)


scaler = StandardScaler()
X_train['Amount'] = scaler.fit_transform(X_train[['Amount']])
X_test['Amount'] = scaler.transform(X_test[['Amount']])


lr = LogisticRegression()
lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

print("🔹 Logistic Regression Results:")
print(classification_report(y_test, y_pred_lr))


dt = DecisionTreeClassifier(random_state=42, max_depth=5)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

print("🔹 Decision Tree Results:")
print(classification_report(y_test, y_pred_dt))


rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("🔹 Random Forest Results:")
print(classification_report(y_test, y_pred_rf))


models = {'Logistic Regression': (y_test, y_pred_lr),
          'Decision Tree': (y_test, y_pred_dt),
          'Random Forest': (y_test, y_pred_rf)}

for name, (true, pred) in models.items():
    print(f"\n📌 {name}")
    print("Accuracy:", accuracy_score(true, pred))
    print("ROC-AUC:", roc_auc_score(true, pred))
    print("Confusion Matrix:\n", confusion_matrix(true, pred))


plt.figure(figsize=(8,6))

for name, model in zip(['LR','DT','RF'], [lr, dt, rf]):
    y_pred_prob = model.predict_proba(X_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    plt.plot(fpr, tpr, label=name)

plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend()
plt.show()

