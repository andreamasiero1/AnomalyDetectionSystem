import numpy as np
import pandas as pd

# Meaning of the values in the 'labels' column
label_names = {
    0: 'stato normale',
    1: 'anomalia GPS',
    2: 'anomalia accelerometro',
    3: 'anomalia motore (engine)',
    4: 'anomalia radiocomando (RC)',
}

LABEL_COL = 'labels'

data = pd.read_csv('data/Fusion_Data.csv')
data.columns = data.columns.str.strip()  # Remove leading/trailing whitespace from column names

# Features = all sensor columns (exclude timestamp and the label)
selected_features = [c for c in data.columns if c not in ('timestamp', LABEL_COL)]
data = data[selected_features + [LABEL_COL]]

before = len(data)
data[selected_features] = data[selected_features].apply(pd.to_numeric, errors='coerce')  # Convert features to numeric
data[selected_features] = data[selected_features].replace([np.inf, -np.inf], np.nan)  # Replace infinite values with NaN
data = data.dropna()  # Drop rows with missing values
print(f"Removed {before - len(data)} rows with missing or invalid values.")

before_dup = len(data)
data = data.drop_duplicates(subset=selected_features, keep=False)  # Drop duplicate rows based on features
print(f"Removed {before_dup - len(data)} duplicate rows.")

print(data[LABEL_COL].map(label_names).value_counts())
print(data.head())

from sklearn.svm import OneClassSVM
from sklearn.inspection import DecisionBoundaryDisplay

import matplotlib.pyplot as plt
