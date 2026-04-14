import pandas as pd
import os

# Load preprocessed data
df = pd.read_csv("outputs/preprocessed_salary.csv")

# Create new features
df["Experience_Squared"] = df["Experience"] ** 2
df["Year_Offset"] = df["Year"] - df["Year"].min()

# Career level feature
def career_level(exp):
    if exp < 3:
        return "Junior"
    elif exp < 8:
        return "Mid"
    else:
        return "Senior"

df["Career_Level"] = df["Experience"].apply(career_level)

# Encode career level
career_mapping = {"Junior": 0, "Mid": 1, "Senior": 2}
df["Career_Level_Encoded"] = df["Career_Level"].map(career_mapping)

# Save featured dataset
os.makedirs("outputs", exist_ok=True)
df.to_csv("outputs/featured_salary.csv", index=False)

print("Feature Engineering completed successfully.")
print(df.head())