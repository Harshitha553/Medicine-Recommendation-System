import pandas as pd

# Load training dataset
df = pd.read_csv("datasets/Training.csv")

# Get unique diseases
diseases = df["Disease"].unique()

# -------------------------------
# Description Dataset
# -------------------------------

description_df = pd.DataFrame({
    "Disease": diseases,
    "Description": ["Add description here"] * len(diseases)
})

description_df.to_csv(
    "datasets/description.csv",
    index=False
)

# -------------------------------
# Medications Dataset
# -------------------------------

medications_df = pd.DataFrame({
    "Disease": diseases,
    "Medication": ["Add medication here"] * len(diseases)
})

medications_df.to_csv(
    "datasets/medications.csv",
    index=False
)

# -------------------------------
# Diet Dataset
# -------------------------------

diets_df = pd.DataFrame({
    "Disease": diseases,
    "Diet": ["Add diet here"] * len(diseases)
})

diets_df.to_csv(
    "datasets/diets.csv",
    index=False
)

# -------------------------------
# Workout Dataset
# -------------------------------

workout_df = pd.DataFrame({
    "Disease": diseases,
    "Workout": ["Add workout here"] * len(diseases)
})

workout_df.to_csv(
    "datasets/workout_df.csv",
    index=False
)

print("All datasets created successfully")