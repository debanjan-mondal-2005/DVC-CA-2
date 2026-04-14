import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("outputs/preprocessed_salary.csv")

print(df.describe())

# Experience distribution
plt.figure(figsize=(6, 4))
df["Experience"].hist(bins=10)
plt.title("Experience Distribution")
plt.xlabel("Experience")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/plots/experience_distribution.png")
plt.close()

# Salary distribution
plt.figure(figsize=(6, 4))
df["Salary"].hist(bins=10)
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/plots/salary_distribution.png")
plt.close()

# Scatter plot
plt.figure(figsize=(6, 4))
plt.scatter(df["Experience"], df["Salary"])
plt.title("Experience vs Salary")
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.tight_layout()
plt.savefig("outputs/plots/experience_vs_salary.png")
plt.close()

print("EDA completed. Plots saved in outputs/plots/")