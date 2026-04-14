import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load featured data
df = pd.read_csv("outputs/featured_salary.csv")

# Input and target
X = df[["Year", "Experience", "Experience_Squared", "Year_Offset", "Career_Level_Encoded"]]
y = df["Salary"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model 1: Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_pred = lr_model.predict(X_test)
lr_r2 = r2_score(y_test, lr_pred)

# Model 2: Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_r2 = r2_score(y_test, rf_pred)

print("Linear Regression R2 Score:", lr_r2)
print("Random Forest R2 Score:", rf_r2)

# Select best model
if rf_r2 > lr_r2:
    best_model = rf_model
    best_model_name = "random_forest_salary.pkl"
    print("\nBest Model: Random Forest Regressor")
else:
    best_model = lr_model
    best_model_name = "linear_regression_salary.pkl"
    print("\nBest Model: Linear Regression")

# Save model and test data
os.makedirs("outputs/models", exist_ok=True)
joblib.dump(best_model, f"outputs/models/{best_model_name}")
joblib.dump((X_test, y_test), "outputs/models/test_data.pkl")

print("\nModel Training completed successfully.")