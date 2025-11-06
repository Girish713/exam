#15.	Apply suitable regression algorithms to model and predict a continuous variable from given input features, covering all stages from data preprocessing to model evaluation.
# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
# Example dataset: Predicting house price based on features
data = pd.DataFrame({
    'Area': [1000, 1500, 800, 1200, 2000, 2200, 1800, 2500, 1600, 1400],
    'Bedrooms': [2, 3, 2, 3, 4, 4, 3, 5, 3, 2],
    'Age': [10, 5, 15, 8, 4, 3, 6, 2, 7, 9],
    'Price': [150000, 200000, 120000, 180000, 250000, 270000, 230000, 300000, 210000, 170000]
})

print("Initial Data:\n", data.head())

# ----------------------------
# Step 2: Data Preprocessing
# ----------------------------
X = data.drop('Price', axis=1)  # Features
y = data['Price']               # Target variable

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# Step 3: Model Building
# ----------------------------
# Linear Regression
lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)

# Decision Tree Regressor
tree_model = DecisionTreeRegressor(random_state=42)
tree_model.fit(X_train_scaled, y_train)

# ----------------------------
# Step 4: Model Prediction
# ----------------------------
lin_pred = lin_model.predict(X_test_scaled)
tree_pred = tree_model.predict(X_test_scaled)

# ----------------------------
# Step 5: Model Evaluation
# ----------------------------
def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"\n=== {model_name} ===")
    print(f"RMSE: {rmse:.2f}")
    print(f"R² Score: {r2:.2f}")

evaluate_model(y_test, lin_pred, "Linear Regression")
evaluate_model(y_test, tree_pred, "Decision Tree Regressor")

# ----------------------------
# Step 6: Model Comparison
# ----------------------------
lin_r2 = r2_score(y_test, lin_pred)
tree_r2 = r2_score(y_test, tree_pred)

if tree_r2 > lin_r2:
    print("\n✅ Decision Tree performed better.")
else:
    print("\n✅ Linear Regression performed better.")
