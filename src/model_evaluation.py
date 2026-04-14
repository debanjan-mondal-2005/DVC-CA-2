import joblib
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

rf_path = "outputs/models/random_forest_salary.pkl"
lr_path = "outputs/models/linear_regression_salary.pkl"

# Load best available model
if os.path.exists(rf_path):
    model = joblib.load(rf_path)
    model_name = "Random Forest Regressor"
elif os.path.exists(lr_path):
    model = joblib.load(lr_path)
    model_name = "Linear Regression"
else:
    raise FileNotFoundError("No trained model file found in outputs/models/")

# Load test data
X_test, y_test = joblib.load("outputs/models/test_data.pkl")

# Prediction
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Evaluation completed successfully.")
print("Model Used:", model_name)
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)