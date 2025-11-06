#Implement a regression model using ensemble learning techniques to predict a continuous target variable, including preprocessing, feature selection, model training, and evaluation.


# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
# Example dataset: Predict house prices
data = pd.DataFrame({
    'Area': [1200, 1500, 800, 950, 1800, 2000, 1700, 2100, 1600, 1550],
    'Bedrooms': [2, 3, 2, 2, 4, 3, 3, 4, 3, 3],
    'Bathrooms': [1, 2, 1, 1, 2, 2, 2, 3, 2, 2],
    'Age': [10, 5, 20, 15, 7, 3, 8, 4, 6, 9],
    'Price': [200000, 250000, 150000, 160000, 300000, 330000, 310000, 350000, 280000, 260000]
})

# ----------------------------
# Step 2: Preprocessing
# ----------------------------
X = data.drop('Price', axis=1)   # Features
y = data['Price']                # Target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# Step 3: Feature Selection (optional example)
# ----------------------------
# Keep all features here since dataset is small
selected_features = X.columns
print("Selected Features:", list(selected_features))

# ----------------------------
# Step 4: Model Training
# ----------------------------
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
gb_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)

rf_model.fit(X_train_scaled, y_train)
gb_model.fit(X_train_scaled, y_train)

# ----------------------------
# Step 5: Model Evaluation
# ----------------------------
# Random Forest
rf_pred = rf_model.predict(X_test_scaled)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_r2 = r2_score(y_test, rf_pred)

# Gradient Boosting
gb_pred = gb_model.predict(X_test_scaled)
gb_rmse = np.sqrt(mean_squared_error(y_test, gb_pred))
gb_r2 = r2_score(y_test, gb_pred)

print("\n--- Random Forest Results ---")
print(f"RMSE: {rf_rmse:.2f}")
print(f"R² Score: {rf_r2:.2f}")

print("\n--- Gradient Boosting Results ---")
print(f"RMSE: {gb_rmse:.2f}")
print(f"R² Score: {gb_r2:.2f}")

# ----------------------------
# Step 6: Compare Models
# ----------------------------
if rf_r2 > gb_r2:
    print("\n✅ Random Forest performed better.")
else:
    print("\n✅ Gradient Boosting performed better.")
