## Main module to orchestrate
import logging
from pandas import read_csv
from src.etl.extract import extract_data
from src.etl.transform import transform_data
from src.etl.load import load_data
from src.ml.features import preprocessor
from src.ml.train import *
from src.ml.evaluate import evaluate_model, evaluate_tuned_model, save_model_evaluation

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
  handlers=[
    logging.StreamHandler(),
    logging.FileHandler('logs/etl.log', mode='a')
  ],
  force=True
)

def main():
  ## Extract data
  filepath = 'data/raw/'
  filename = 'heart_disease_dataset.csv'
  df_raw = extract_data(filepath, filename)

  ## Transform data
  transformed_df = transform_data(df_raw)

  ## Load data
  filepath = 'data/processed/'
  filename = 'cleaned_dataset.csv'
  load_data(transformed_df, filepath, filename)

  ## Preprocessing
  df = read_csv('data/processed/cleaned_dataset.csv')
  prepro = preprocessor()

  ## Feature and Target Split
  X, y = split_xy(df)

  ## Train-Test Split
  X_train, X_test, y_train, y_test = split_traintest(X, y)

  ## Logistic Regression Model
  lr_baseline = train_logistic_regression_baseline(prepro, X_train, y_train)

  ## Support Vector Classification (SVC)
  svc_baseline = train_linear_svc_baseline(prepro, X_train, y_train)

  ## Hyperparameter Tuning
  lr_best = tune_model_lr(lr_baseline, X_train, y_train)
  svc_best = tune_model_lin_svc(svc_baseline, X_train, y_train)

  ## Evaluate Model
  eval_baseline_lr = evaluate_model(lr_baseline, X_test, y_test)
  eval_baseline_svc = evaluate_model(svc_baseline, X_test, y_test)

  ## Evaluate Best Model - After Hyperparameter Tuning
  eval_best_lr = evaluate_tuned_model(lr_best, X_test, y_test)
  eval_best_svc = evaluate_tuned_model(svc_best, X_test, y_test)

  ## Save model
  save_model_evaluation(
  'reports/model_evaluation.txt',
  'Logistic Regression Baseline Model',
  eval_baseline_lr
  )

  save_model_evaluation(
    'reports/model_evaluation.txt',
    'Logistic Regression Best Model',
    eval_best_lr
  )

  save_model_evaluation(
    'reports/model_evaluation.txt',
    'SVC Baseline Model',
    eval_baseline_svc
  )

  save_model_evaluation(
    'reports/model_evaluation.txt',
    'SVC Best Model',
    eval_best_svc
  )

if __name__ == '__main__':
  main()
