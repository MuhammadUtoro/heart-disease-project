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
## First we do the supervised learning - Linear Regression
from sklearn.linear_model import LogisticRegression
# %%
## We make pipeline for the baseline model
lr_baseline_pipeline = Pipeline(steps=[
  ('preprocessor', preprocessor),
  ('lr_model', LogisticRegression(
    class_weight='balanced',
    solver='lbfgs',
    random_state=42,
    max_iter=1000
  ))
])
# %%
## Fit the model
lr_baseline_pipeline.fit(X_train, y_train)
# %%
## Predict and score
y_pred_base = lr_baseline_pipeline.predict(X_test)
lr_baseline_pipeline.score(X_test, y_test)
# %%
## Evaluate the model
from sklearn.metrics import classification_report, confusion_matrix
confusion_matrix_base = confusion_matrix(y_test, y_pred_base)
class_report_base = classification_report(y_test, y_pred_base)
# %%
print(confusion_matrix_base)
print('---------------------------------')
print(class_report_base)
# %%
## Now we do hyperparameter tuning
from sklearn.model_selection import GridSearchCV
grid_search = [
  {"lr_model__class_weight": ['balanced']},
  {"lr_model__solver": ['lbfgs', 'liblinear']},
  {"lr_model__C": [10, 100]},
  {"lr_model__max_iter": [100, 1000]}
]

scoring = {
  "recall": "recall",
  "f1": "f1"
}
# %%
gridCV = GridSearchCV(
  estimator=lr_baseline_pipeline,
  param_grid=grid_search,
  scoring=scoring,
  refit="f1",
  cv=3,
  return_train_score=True,
  n_jobs=-1
)
# %%
## Fit the model
gridCV.fit(X_train, y_train)
# %%
## Find the best estimator
gridCV.best_estimator_
# %%
print(gridCV.best_params_)
print(gridCV.best_score_)
# %%
y_pred_best = gridCV.best_estimator_.predict(X_test)
# %%
confusion_matrix_best = confusion_matrix(y_test, y_pred_best)
class_report_best = classification_report(y_test, y_pred_best)
# %%
print(confusion_matrix_best)
print('-------------------------------------')
print(class_report_best)
# %%
## Now we use Support Vector Machine (SVM)
from sklearn.svm import LinearSVC
svm_base_pipeline = Pipeline(steps=[
  ('preprocessor', preprocessor),
  ('lin_svc', LinearSVC(
    C=1.0,
    penalty='l2',
    loss='squared_hinge',
    class_weight='balanced',
    max_iter=1000,
    random_state=42
  ))
])
# %%
## Fit the model
svm_base_pipeline.fit(X_train, y_train)
# %%
## Check score
y_pred_base_svm = svm_base_pipeline.predict(X_test)
svm_base_pipeline.score(X_test, y_test)
# %%
## Evaluate the model
tn_base, fp_base, fn_base, tp_base = confusion_matrix(y_test, y_pred_base_svm).ravel()
class_report_base_svm = classification_report(y_test, y_pred_base_svm)
# %%
print(np.array([[tn_base, fp_base], [fn_base, tp_base]]))
print("-------------------------")
print(class_report_base_svm)
# %%
## Hyperparameter tuning
grid_search_svm = [
  {"lin_svc__loss": ["square_hinge", "hinge"], "lin_svc__C": [1, 10, 50, 100], "lin_svc__max_iter": [100, 1000], "lin_svc__class_weight": ["balanced"]}
]
# %%
gridCV_svm = GridSearchCV(
  estimator=svm_base_pipeline,
  param_grid=grid_search_svm,
  scoring=scoring,
  refit='f1',
  cv=3,
  return_train_score=True,
  n_jobs=-1
)
# %%
## Fit
gridCV_svm.fit(X_test, y_test)
# %%
print(gridCV_svm.best_params_)
print(gridCV_svm.best_score_)
# %%
y_pred_best_svc = gridCV.best_estimator_.predict(X_test)
# %%
tn_best, fp_best, fn_best, tp_best = confusion_matrix(y_test, y_pred_best_svc).ravel()
class_report_best = classification_report(y_test, y_pred_best_svc)
# %%
print(np.array([
  [tn_best, fp_best],
  [fn_best, tp_best]
]))
print("--------------------------")
print(class_report_best)
# %%
