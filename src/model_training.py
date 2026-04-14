import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("outputs/featured_salary.csv")

X = df[["Year", "Experience", "Career_Level_Encoded", "Experience_Squared"]]
y = df["Salary"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "outputs/models/linear_regression_salary.pkl")
joblib.dump((X_test, y_test), "outputs/models/test_data.pkl")

print("Model Training completed.")
print("Train Score:", model.score(X_train, y_train))
print("Test Score:", model.score(X_test, y_test))