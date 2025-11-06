#13.	Implement a classification model using suitable machine learning algorithms to categorize data instances into distinct classes, including preprocessing, feature engineering, model building, and performance evaluation.

# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
# Example dataset: Predict whether a student passes (1) or fails (0)
data = pd.DataFrame({
    'Hours_Studied': [2, 3, 4, 5, 6, 1, 8, 7, 3, 9, 10, 5],
    'Sleep_Hours': [6, 7, 5, 8, 7, 5, 6, 7, 6, 8, 9, 7],
    'Attendance': [70, 80, 65, 85, 90, 60, 95, 88, 72, 96, 98, 84],
    'Pass': [0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1]
})

# ----------------------------
# Step 2: Preprocessing
# ----------------------------
X = data.drop('Pass', axis=1)
y = data['Pass']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# Step 3: Feature Engineering (optional example)
# ----------------------------
# Add new feature - total_effort (combination of hours studied & attendance)
data['Total_Effort'] = data['Hours_Studied'] * data['Attendance']

# ----------------------------
# Step 4: Model Building
# ----------------------------
# Logistic Regression
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

# Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# ----------------------------
# Step 5: Model Evaluation
# ----------------------------
# Logistic Regression
log_pred = log_model.predict(X_test_scaled)
log_acc = accuracy_score(y_test, log_pred)

# Random Forest
rf_pred = rf_model.predict(X_test_scaled)
rf_acc = accuracy_score(y_test, rf_pred)

# ----------------------------
# Step 6: Display Results
# ----------------------------
print("=== Logistic Regression Results ===")
print("Accuracy:", round(log_acc * 100, 2), "%")
print("Confusion Matrix:\n", confusion_matrix(y_test, log_pred))
print("Classification Report:\n", classification_report(y_test, log_pred))

print("\n=== Random Forest Results ===")
print("Accuracy:", round(rf_acc * 100, 2), "%")
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print("Classification Report:\n", classification_report(y_test, rf_pred))

# Compare which model performs better
if rf_acc > log_acc:
    print("\n✅ Random Forest performed better.")
else:
    print("\n✅ Logistic Regression performed better.")
