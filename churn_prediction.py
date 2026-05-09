
# CUSTOMER CHURN PREDICTION PROJECT


# Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report

# LOAD DATASET


df = pd.read_csv("Churn_Modelling.csv")


# SHOW DATA


print("\nFirst 5 Rows:\n")
print(df.head())

print("\nDataset Info:\n")
print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())

# ==========================================
# DATA CLEANING
# ==========================================

# Remove unnecessary columns
df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)


# ENCODE CATEGORICAL DATA


# Encode Geography column
geo_encoder = LabelEncoder()
df['Geography'] = geo_encoder.fit_transform(df['Geography'])

# Encode Gender column
gender_encoder = LabelEncoder()
df['Gender'] = gender_encoder.fit_transform(df['Gender'])

print("\nEncoded Data:\n")
print(df.head())


# DEFINE FEATURES AND TARGET
# ==========================================

# Features
X = df.drop('Exited', axis=1)

# Target
y = df['Exited']

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# LOGISTIC REGRESSION MODEL
# ==========================================

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

print("\n==========================================")
print("LOGISTIC REGRESSION RESULTS")
print("==========================================")

print("\nAccuracy:")
print(accuracy_score(y_test, lr_predictions))

print("\nClassification Report:")
print(classification_report(y_test, lr_predictions))

# ==========================================
# RANDOM FOREST MODEL
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("\n==========================================")
print("RANDOM FOREST RESULTS")
print("==========================================")

print("\nAccuracy:")
print(accuracy_score(y_test, rf_predictions))

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

# ==========================================
# SAMPLE PREDICTION
# ==========================================

sample_customer = [X_test.iloc[0]]

prediction = rf_model.predict(sample_customer)

print("\n==========================================")
print("SAMPLE CUSTOMER PREDICTION")
print("==========================================")

if prediction[0] == 1:
    print("Customer Will Churn")
else:
    print("Customer Will Stay")

print("\nProject Completed Successfully!")
# ==========================================
# VISUALIZATIONS
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

# Churn Count Plot
plt.figure(figsize=(6,4))
sns.countplot(x='Exited', data=df)

plt.title("Customer Churn Count")
plt.xlabel("Exited")
plt.ylabel("Count")

plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,8))

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')

plt.title("Correlation Heatmap")

plt.show()