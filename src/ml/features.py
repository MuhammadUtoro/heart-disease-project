# %%
## This module is to handle data to be prepared for training
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# %%
## Load the data
df = pd.read_csv('../../data/processed/cleaned_dataset.csv')
# %%
df.info()
# %%
## Split numerical and categorical features
numerical_feats = [
  'age', 'cholesterol', 'blood_pressure',
  'heart_rate', 'exercise_hours', 'stress_level',
  'blood_sugar'
]
categorical_feats = [
  'gender', 'smoking', 'alcohol_intake',
  'family_history', 'diabetes', 'obesity',
  'exercise_induced_angina', 'chest_pain_type'
]
target = 'heart_disease'
# %%
## Using Pipelines and ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
# %%
## Numerical features
numerical_pipeline = Pipeline(steps=[
  ('imputer', SimpleImputer(strategy='median')),
  ('scaler', StandardScaler())
])
# %%
## Categorical features
from sklearn.preprocessing import OneHotEncoder
categorical_pipeline = Pipeline(steps=[
  ('imputer', SimpleImputer(strategy='most_frequent')),
  ('ohe', OneHotEncoder(handle_unknown='ignore'))
])
# %%
from sklearn.compose import ColumnTransformer
preprocessor = ColumnTransformer(transformers=[
  ('numerical', numerical_pipeline, numerical_feats),
  ('categorical', categorical_pipeline, categorical_feats)
])
# %%
