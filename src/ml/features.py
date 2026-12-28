# %%
## This module is to handle data to be prepared for training
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

def preprocessor():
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

  numerical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
  ])

  categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore'))
  ])

  preprocessor = ColumnTransformer(transformers=[
    ('numerical', numerical_pipeline, numerical_feats),
    ('categorical', categorical_pipeline, categorical_feats)
  ])
  return preprocessor