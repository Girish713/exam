#17.	Implement a classification model using suitable supervised learning algorithms to categorize data instances into predefined classes. Evaluate the model performance using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
# Example dataset: Predict if a student passes (1) or fails (0)
data = pd.DataFrame({
    'Hours_Studied': [2, 3, 4, 5, 6, 1, 8, 7, 3, 9, 10, 5, 6, 2, 4],
    'Sleep_Hours': [6, 7, 5, 8, 7, 5, 6, 7, 6, 8, 9, 7, 7, 5, 6],
    'Attendance': [70, 80, 65, 85, 90, 60, 95, 88, 72, 96, 98, 84, 85, 68, 75],
    'Pass': [0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0]
})

print("Initial Data:\n", data.head())

# ----------------------------
# Step 2: Data Preprocessing
# ----------------------------
X = data.drop('Pass', axis=1)  # Features
y = data['Pass']               # Target variable

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Scale features for better model performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# Step 3: Model Building
# ----------------------------
# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

# Decision Tree Classifier
tree_model = DecisionTreeClassifier(random_state=42)
tree_model.fit(X_train_scaled, y_train)

# ----------------------------
# Step 4: Predictions
# ----------------------------
log_pred = log_model.predict(X_test_scaled)
tree_pred = tree_model.predict(X_test_scaled)

# ----------------------------
# Step 5: Evaluation Function
# ----------------------------
def evaluate_model(y_true, y_pred, model_name):
    print(f"\n=== {model_name} ===")
    print("Accuracy :", round(accuracy_score(y_true, y_pred) * 100, 2), "%")
    print("Precision:", round(precision_score(y_true, y_pred), 2))
    print("Recall   :", round(recall_score(y_true, y_pred), 2))
    print("F1-Score :", round(f1_score(y_true, y_pred), 2))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred))

# Evaluate both models
evaluate_model(y_test, log_pred, "Logistic Regression")
evaluate_model(y_test, tree_pred, "Decision Tree Classifier")

# ----------------------------
# Step 6: Compare Model Performance
# ----------------------------
log_acc = accuracy_score(y_test, log_pred)
tree_acc = accuracy_score(y_test, tree_pred)

if tree_acc > log_acc:
    print("\n✅ Decision Tree performed better overall.")
else:
    print("\n✅ Logistic Regression performed better overall.")
