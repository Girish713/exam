from sklearn.datasets import load_iris 
from sklearn.linear_model import LogisticRegression 
from sklearn.model_selection import train_test_split 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix 
 
 
# Load dataset 
iris = load_iris() 
X = iris.data[:, :2]  # Use first 2 features for simplicity 
y = (iris.target == 0).astype(int)  # Setosa = 1, Others = 0 
 
# Split data 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42) 
 
# Train logistic regression 
log_model = LogisticRegression() 
log_model.fit(X_train, y_train) 
y_pred = log_model.predict(X_test) 
