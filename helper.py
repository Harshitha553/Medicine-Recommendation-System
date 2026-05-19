import pandas as pd

# Load datasets
description_df = pd.read_csv("datasets/description.csv")

diets_df = pd.read_csv("datasets/diets.csv")

workout_df = pd.read_csv("datasets/workout_df.csv")

precautions_df = pd.read_csv("datasets/precautions_df.csv")

medications_df = pd.read_csv("datasets/medications.csv")

# -----------------------------
# DESCRIPTION
# -----------------------------

def get_description(disease):

    row = description_df[
        description_df['Disease'] == disease
    ]

    if row.empty:
        return "No description available"

    return row.iloc[0]['Description']


# -----------------------------
# DIETS
# -----------------------------

def get_diets(disease):

    row = diets_df[
        diets_df['Disease'] == disease
    ]

    if row.empty:
        return []

    return row['Diet'].tolist()


# -----------------------------
# WORKOUTS
# -----------------------------

def get_workouts(disease):

    row = workout_df[
        workout_df['Disease'] == disease
    ]

    if row.empty:
        return []

    return row['Workout'].tolist()


# -----------------------------
# PRECAUTIONS
# -----------------------------

def get_precautions(disease):

    row = precautions_df[
        precautions_df['Disease'] == disease
    ]

    if row.empty:
        return []

    precautions = row.iloc[0, 1:].dropna().tolist()

    return precautions
def get_medications(disease):

    row = medications_df[
        medications_df['Disease'] == disease
    ]

    if row.empty:
        return []

    return row['Medication'].tolist()