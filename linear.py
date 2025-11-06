import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import r2_score 
 
# Dataset: Study Hours vs Exam Scores 
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9]).reshape(-1, 1) 
y = np.array([35, 40, 50, 55, 60, 65, 70, 78, 85]) 
 
# Model training 
model = LinearRegression() 
model.fit(X, y) 
y_pred = model.predict(X) 
 
# Visualization 
plt.scatter(X, y, color='blue', label='Actual') 
plt.plot(X, y_pred, color='red', label='Predicted') 
plt.title('Linear Regression') 
plt.xlabel('Study Hours') 
plt.ylabel('Exam Score') 
plt.legend() 
plt.grid(True) 
plt.show() 
 
 
# Evaluation 
print("Linear Regression R² Score:", r2_score(y, y_pred)) 
