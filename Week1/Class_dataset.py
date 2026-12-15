## Import all Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

## Load Dataset
df = pd.read_csv("C:/Users/KIIT/ML_CSE48/Week1/Iris.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())

## Separate Features and Target Variable
df = df.drop(columns=["Id"], errors="ignore")

X = df.drop("Species", axis=1)
y = df["Species"]

## Split the Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

## train Ml Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

## Make Predictions
y_pred = model.predict(X_test)
print("Predictions:", y_pred)

## Evaluate the Model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))


## Predict the new flower
sample = [[5.1, 3.5, 1.4, 0.2]]
prediction = model.predict(sample)
print("Predicted Species:", prediction[0])