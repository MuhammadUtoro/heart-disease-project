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
## This would be moved to other modules, but for now it will stay here
## We split the data into features (X) and target (y)
X = df.drop('heart_disease', axis=1)
y = df['heart_disease']
# %%
## Split into training and test data
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
  X, y,
  test_size=0.2,
  random_state=42
)
# %%
## Apply the preprocessor
X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)
# %%
## First we do the supervised learning - Linear Regression
from sklearn.linear_model import LogisticRegression
lr_model = LogisticRegression(
  class_weight='balanced',
  random_state=42,
  solver='lbfgs',
)
# %%
## Fit the model
lr_model.fit(X_train_proc, y_train)
# %%
## Check score
y_pred = lr_model.predict(X_test_proc)
lr_model.score(X_test_proc, y_test)
# %%
## Classification Report, Confusion Matrix
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
confusion_matrix(y_test, y_pred)
# %%
print(classification_report(y_test, y_pred))
# %%
