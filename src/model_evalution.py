import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

model = joblib.load("outputs/models/linear_regression_salary.pkl")
X_test, y_test = joblib.load("outputs/models/test_data.pkl")

y_pred = model.predict(X_test)

print("Model Evaluation completed.")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))