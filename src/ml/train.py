## This module is to handle model training
from src.ml.features import preprocessor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV

def split_xy(df):
  X = df.drop('heart_disease', axis=1)
  y = df['heart_disease']
  return X, y

def split_traintest(x, y, test_size=0.2, random_state=42):
  X_train, X_test, y_train, y_test = train_test_split(
    x,y,
    test_size=test_size,
    random_state=random_state,
    stratify=y
  )
  print(X_train.shape)
  print(X_test.shape)
  print(y_train.shape)
  print(y_test.shape)
  return X_train, X_test, y_train, y_test

def train_logistic_regression_baseline(preprocessor, X_train, y_train):
  lr_baseline_pipeline = Pipeline(steps=[
    ('prepro', preprocessor),
    ('lr_model', LogisticRegression(
      class_weight='balanced',
      random_state=42,
      max_iter=1000
    ))
  ])
  lr_baseline_pipeline.fit(X_train, y_train)
  return lr_baseline_pipeline

def tune_model_lr(base_model, X_train, y_train):
  grid_search = [
    {'lr_model__solver': ['lbfgs', 'liblinear']},
    {'lr_model__C': [10, 100]},
    {'lr_model__max_iter': [100, 1000]}
  ]

  scoring = {
    'recall': 'recall',
    'f1': 'f1',
    'precision': 'precision'
  }

  gridCV = GridSearchCV(
    estimator=base_model,
    param_grid=grid_search,
    scoring=scoring,
    refit='f1',
    cv=3,
    return_train_score=True,
    n_jobs=1,
    error_score='raise'
  )

  gridCV.fit(X_train, y_train)
  return gridCV

def train_linear_svc_baseline(preprocessor, X_train, y_train):
  lin_svc_baseline = Pipeline(steps=[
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
  lin_svc_baseline.fit(X_train, y_train)
  return lin_svc_baseline

def tune_model_lin_svc(base_model, X_train, y_train):
  grid_search = [
    {'lin_svc__loss': ['squared_hinge', 'hinge']},
    {'lin_svc__C': [1, 10, 50, 100]},
    {'lin_svc__max_iter': [100, 1000]},
    {'lin_svc__class_weight': ['balanced']}
  ]

  scoring = {
    'recall': 'recall',
    'f1': 'f1',
    'precision': 'precision'
  }

  gridCV = GridSearchCV(
    estimator=base_model,
    param_grid=grid_search,
    scoring=scoring,
    refit='f1',
    cv=3,
    return_train_score=True,
    n_jobs=1
  )

  gridCV.fit(X_train, y_train)
  return gridCV
