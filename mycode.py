import pandas as pd
import numpy as np

np.random.seed(42)
rows = 100
years = np.random.randint(2000, 2025, rows)
experience = np.random.randint(0, 20, rows)

salary = 30000 + (experience * 5000) + np.random.randint(-5000, 5000, rows)
data = pd.DataFrame({
    "Year": years,
    "Experience": experience,
    "Salary": salary
})
data.to_csv("salary_dataset.csv", index=False)
print("Dataset created successfully!")
print(data.head())