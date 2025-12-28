# ===============================
# Task 03: Decision Tree Classifier
# Bank Marketing Dataset
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ===============================
# Load Dataset
# ===============================
df = pd.read_csv("bank.csv", sep=';')

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

# ===============================
# Data Preprocessing
# ===============================

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

print("\nData after encoding:")
print(df.head())

# ===============================
# Feature Selection
# ===============================
X = df.drop('y', axis=1)   # Features
y = df['y']               # Target (purchase yes/no)

# ===============================
# Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ===============================
# Train Decision Tree Model
# ===============================
model = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
model.fit(X_train, y_train)

# ===============================
# Prediction
# ===============================
y_pred = model.predict(X_test)

# ===============================
# Model Evaluation
# ===============================
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ===============================
# Visualize Decision Tree
# ===============================
plt.figure(figsize=(20,10))
plot_tree(
    model,
    feature_names=X.columns,
    class_names=['No', 'Yes'],
    filled=True
)
plt.title("Decision Tree - Bank Marketing Dataset")
plt.show()
