import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path

# Create heart scaler (identity-like for now, can be fine-tuned later)
scaler = StandardScaler()
# Fit on reasonable default values for heart features
X_dummy = np.array([[60, 1, 1, 120, 200, 0, 2, 100, 0, 1, 1, 0, 1]])
scaler.fit(X_dummy)
joblib.dump(scaler, 'models/heart/scaler_heart.pkl')
print('✓ Created scaler_heart.pkl')

# Create stroke label encoders
label_encoders = {}
categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

# Define realistic values for each categorical feature
encoders_data = {
    'gender': ['Female', 'Male', 'Other'],
    'ever_married': ['No', 'Yes'],
    'work_type': ['Govt_job', 'Never_worked', 'Private', 'Self-employed', 'children'],
    'Residence_type': ['Rural', 'Urban'],
    'smoking_status': ['Unknown', 'formerly smoked', 'never smoked', 'smokes']
}

for col, values in encoders_data.items():
    le = LabelEncoder()
    le.fit(values)
    label_encoders[col] = le

joblib.dump(label_encoders, 'models/stroke/label_encoders.pkl')
print('✓ Created label_encoders.pkl')

print('All missing files created successfully!')
