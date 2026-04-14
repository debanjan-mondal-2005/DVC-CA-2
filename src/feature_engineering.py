import pandas as pd

df = pd.read_csv("D:\Semester 4 LPU\DVC_GIT_CA2\outputs\preprocessed_salary.csv")

def career_level(exp):
    if exp < 3:
        return "Junior"
    elif exp < 8:
        return "Mid"
    else:
        return "Senior"

df["Career_Level"] = df["Experience"].apply(career_level)

mapping = {"Junior": 0, "Mid": 1, "Senior": 2}
df["Career_Level_Encoded"] = df["Career_Level"].map(mapping)
df["Experience_Squared"] = df["Experience"] ** 2

df.to_csv("outputs/featured_salary.csv", index=False)

print("Feature Engineering completed.")
print(df.head())