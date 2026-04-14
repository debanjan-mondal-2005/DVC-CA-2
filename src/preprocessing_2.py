import pandas as pd
import os

# Load dataset
df = pd.read_csv("data/salary_dataset.csv")

print("Original Shape:", df.shape)
print("\nMissing Values Before Preprocessing:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Ensure numeric columns are valid
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["Experience"] = pd.to_numeric(df["Experience"], errors="coerce")
df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")

# Fill missing values if any
df["Year"] = df["Year"].fillna(df["Year"].median())
df["Experience"] = df["Experience"].fillna(df["Experience"].median())
df["Salary"] = df["Salary"].fillna(df["Salary"].median())

# Clip invalid negative experience values
df["Experience"] = df["Experience"].clip(lower=0)

# Create outputs folder if not exists
os.makedirs("outputs", exist_ok=True)

# Save preprocessed dataset
df.to_csv("outputs/preprocessed_salary.csv", index=False)

print("\nMissing Values After Preprocessing:")
print(df.isnull().sum())
print("\nFinal Shape After Preprocessing:", df.shape)
print("\nPreprocessing completed successfully.")
print(df.head())