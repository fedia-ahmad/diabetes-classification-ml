# Data

Place the original nine-column `diabetes.csv` from the user's academic project here. The private ZIP contains that supplied copy. It resembles the commonly used Pima diabetes classification dataset, but its original distribution source, license, consent terms and provenance have not been verified. Do not publish or redistribute the CSV until you confirm the exact source and permitted terms. Data is excluded from Git by default.

Required columns, in this order for inference: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age; target: Outcome (0 or 1).

Zero is treated as unavailable in Glucose, BloodPressure, SkinThickness, Insulin and BMI. Zero pregnancies remains valid. This convention is a modeling assumption, not a medical assessment.
