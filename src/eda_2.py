import pandas as pd
import matplotlib.pyplot as plt
import os

# Load preprocessed data
df = pd.read_csv("outputs/preprocessed_salary.csv")

# Create plots directory
os.makedirs("outputs/plots", exist_ok=True)

print("Dataset Description:")
print(df.describe())

# 1. Experience distribution
plt.figure(figsize=(6, 4))
plt.hist(df["Experience"], bins=10, edgecolor="black")
plt.title("Experience Distribution")
plt.xlabel("Experience")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/plots/experience_distribution.png")
plt.close()

# 2. Salary distribution
plt.figure(figsize=(6, 4))
plt.hist(df["Salary"], bins=10, edgecolor="black")
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/plots/salary_distribution.png")
plt.close()

# 3. Experience vs Salary
plt.figure(figsize=(6, 4))
plt.scatter(df["Experience"], df["Salary"])
plt.title("Experience vs Salary")
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.tight_layout()
plt.savefig("outputs/plots/experience_vs_salary.png")
plt.close()

# 4. Year vs Salary
plt.figure(figsize=(6, 4))
plt.scatter(df["Year"], df["Salary"])
plt.title("Year vs Salary")
plt.xlabel("Year")
plt.ylabel("Salary")
plt.tight_layout()
plt.savefig("outputs/plots/year_vs_salary.png")
plt.close()

# Correlation
print("\nCorrelation Matrix:")
print(df.corr(numeric_only=True))

print("\nEDA completed successfully. Plots saved in outputs/plots/")