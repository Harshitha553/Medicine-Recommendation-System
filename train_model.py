import pandas as pd
import numpy as np
import pickle
import os

from sklearn.ensemble import RandomForestClassifier

# Create models folder
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("datasets/Training.csv")

# Fill empty values
df.fillna("", inplace=True)

# Get all symptoms
symptom_columns = df.columns[1:]

all_symptoms = []

for col in symptom_columns:
    all_symptoms.extend(df[col].unique())

# Remove duplicates and empty strings
all_symptoms = list(set(all_symptoms))
all_symptoms = [symptom for symptom in all_symptoms if symptom != ""]

# Create symptom index
symptom_index = {symptom: idx for idx, symptom in enumerate(all_symptoms)}

# Prepare training data
X = []
y = []

for _, row in df.iterrows():

    symptoms_vector = [0] * len(all_symptoms)

    for symptom in row[1:]:
        if symptom != "":
            index = symptom_index[symptom]
            symptoms_vector[index] = 1

    X.append(symptoms_vector)
    y.append(row["Disease"])

# Train model
model = RandomForestClassifier()

model.fit(X, y)

# Save model
pickle.dump(model, open("models/disease_model.pkl", "wb"))

# Save symptom list
pickle.dump(all_symptoms, open("models/symptoms.pkl", "wb"))

print("Model trained successfully")