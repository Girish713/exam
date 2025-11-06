from sklearn.datasets import fetch_california_housing 
from sklearn.model_selection import train_test_split 
from sklearn.neighbors import KNeighborsRegressor 
from sklearn.metrics import mean_squared_error 
import numpy as np 
 
# Load dataset 
data = fetch_california_housing() 
X, y = data.data, data.target 
 
# Split data 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42) 
 
# Evaluate different K values 
k_range = range(1, 21) 
mse_scores = [] 
 
for k in k_range: 
    model = KNeighborsRegressor(n_neighbors=k) 
    model.fit(X_train, y_train) 
    y_pred = model.predict(X_test) 
    mse = mean_squared_error(y_test, y_pred) 
    mse_scores.append(mse) 
 
# Plot MSE vs K 
plt.plot(k_range, mse_scores, marker='o', color='red') 
plt.title('k-NN Regression MSE vs K') 
plt.xlabel('K value') 
plt.ylabel('Mean Squared Error') 
plt.grid(True) 
plt.show() 
 
# Best K evaluation 
best_k = mse_scores.index(min(mse_scores)) + 1 
print(f"Best K: {best_k}, Lowest MSE: {min(mse_scores):.4f}") 
