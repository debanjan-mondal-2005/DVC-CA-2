import pandas as pd
df = pd.read_csv("data/salary_dataset.csv")

print("Missing values before preprocessing:")
print(df.isnull().sum())

df = df.drop_duplicates()

df["Experience"] = df["Experience"].clip(lower=0)

df.to_csv("outputs/preprocessed_salary.csv", index=False)

print("\nPreprocessing completed.")
print(df.head())
print("\nShape after preprocessing:", df.shape)