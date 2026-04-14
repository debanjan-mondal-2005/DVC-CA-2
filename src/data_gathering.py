import pandas as pd
df = pd.read_csv("D:\Semester 4 LPU\DVC_GIT_CA2\data\salary_dataset.csv")

print("First 5 rows:")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nInfo:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())