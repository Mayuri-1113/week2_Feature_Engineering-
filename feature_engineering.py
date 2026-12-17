
import pandas as pd

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

print("Original Dataset:")
print(df.head())

# Feature 1: Family Size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Feature 2: Is Alone
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# Feature 3: Title
df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")

# Feature 4: Age Group
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teen", "Adult", "Middle Age", "Senior"]
)

# Feature 5: Fare Per Person
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]

# Save new dataset
df.to_csv("feature_engineered_titanic.csv", index=False)

print("\nNew Features Created Successfully!")
print(df[[
    "FamilySize",
    "IsAlone",
    "Title",
    "AgeGroup",
    "FarePerPerson"
]].head())

print("\nDataset Shape:", df.shape)

print("\n--- Feature Impact Analysis ---")

print("\nSurvival Rate by Family Size:")
print(df.groupby("FamilySize", observed=True)["Survived"].mean())

print("\nSurvival Rate by Age Group:")
print(df.groupby("AgeGroup", observed=True)["Survived"].mean())

print("\nSurvival Rate by Title:")
print(df.groupby("Title")["Survived"].mean())

print("\nSurvival Rate by IsAlone:")
print(df.groupby("IsAlone")["Survived"].mean())

print("\nAverage Fare Per Person:")
print(df["FarePerPerson"].mean())
