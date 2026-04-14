import pandas as pd
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Generate data
rows = 100
years = np.random.randint(2000, 2025, rows)
experience = np.random.randint(0, 20, rows)

# Salary formula (simple realistic relation)
salary = 30000 + (experience * 5000) + np.random.randint(-5000, 5000, rows)

# Create DataFrame
data = pd.DataFrame({
    "Year": years,
    "Experience": experience,
    "Salary": salary
})

# Save dataset
data.to_csv("salary_dataset.csv", index=False)

print("Dataset created successfully!")
print(data.head())