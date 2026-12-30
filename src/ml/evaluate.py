## This module is to handle model evaluation
from sklearn.metrics import confusion_matrix, classification_report, recall_score, f1_score, accuracy_score, precision_score

def evaluate_model(model, X_test, y_test):

  y_pred = model.predict(X_test)
  accuracy = accuracy_score(y_test, y_pred)
  precision = precision_score(y_test, y_pred, zero_division=0)
  f1 = f1_score(y_test, y_pred)
  recall = recall_score(y_test, y_pred)
  tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
  class_report = classification_report(y_test, y_pred, zero_division=0)

  return {
    'predictions': y_pred,
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1': f1,
    'tn': tn,
    'fp': fp,
    'fn': fn,
    'tp': tp,
    'classification_report': class_report
  }

def evaluate_tuned_model(gridCV, X_test, y_test):
  best_model = gridCV.best_estimator_
  results = evaluate_model(best_model, X_test, y_test)

  results['best_params'] = gridCV.best_params_
  results['best_cv_f1'] = gridCV.best_score_

  return results

def save_model_evaluation(filepath, model_name, results):
  with open(filepath, 'a', encoding='utf-8') as file:
    file.write("\n" + "=" * 50 + "\n")
    file.write(f'Model name: {model_name}\n')
    file.write("=" * 50 + "\n")
    for metric, value in results.items():
      file.write(f'{metric.upper()}: \n')
      file.write(f'{value}\n')
