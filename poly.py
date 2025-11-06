from sklearn.preprocessing import PolynomialFeatures 
# Transform to polynomial features 
poly = PolynomialFeatures(degree=2) 
X_poly = poly.fit_transform(X) 
 
# Model training 
poly_model = LinearRegression() 
poly_model.fit(X_poly, y) 
y_poly_pred = poly_model.predict(X_poly) 
 
# Visualization 
plt.scatter(X, y, color='blue', label='Actual') 
plt.plot(X, y_poly_pred, color='green', label='Polynomial Fit') 
plt.title('Polynomial Regression (Degree 2)') 
plt.xlabel('Study Hours') 
plt.ylabel('Exam Score') 
plt.legend() 
plt.grid(True) 
plt.show() 
 
# Evaluation 
print("Polynomial Regression R² Score:", r2_score(y, y_poly_pred)) 
