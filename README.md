## Exploratory Data Analysis (EDA) ##
Exploratory Data Analysis (EDA) was performed to understand the dataset's
structure, assess data quality examine feature distributions, and identify
potential relationship between the input features and the target Variables.

The analysis included dataset overview, univariate, bivariate and multivariate
techniques

### 1. Dataset Overview ###
The dataset contains:
- 1000 samples
- 16 features
- 7 numerical features
- 5 categorical features
- 4 boolean features
- 1 target variables: heart_disease (boolean)
### 2. Data Quality Assessment ###
The initial data inspection identified:
- 340 (34%) missing values in alcohol_intake feature

### 3. Univariate Analysis ###
Univariate analysis was conducted to examine the individual distributions of
the dataset's features.
The following visualisation tools are used:
- histogram: to inspect numerical feature distributions
- countplots: to inspect categorical feature frequencies
- boxplots: to investigate numerical feature spread and potential outliers

### 4. Bivariate and Multivariate Analysis ###
Bivariate analysis was performed using scatterplot to explore relationships
between numerical features.

Multivariate analysis was conducted using pairplotto examine relationships and
potential patterns across multiple numerical values

Correlation analysis was also used to quantify linear relationships between
numerical features and target variable.

### 5. Key Findings ###
The correlation analysis found that age(0.709) and cholesterol (0.429) features have the
strongest positive correlation with heart_disease.

The missing values in Alcohol intake, feature distributions, and potential outliers will be considered during the data preprocessing stage.

The EDA findings will guide subsequent feature engineering, preprocessing, model training, and evaluation.

## Machine Learning - Classification Algorithm ##

### Baseline Model Evaluation

Two baseline classification models were trained and evaluated:

- Logistic Regression
- Support Vector Classifier (SVC)

Both models were evaluated on the same test dataset containing 200 observations (122 negative cases and 78 positive cases).

### Performance Comparison

| Metric | Logistic Regression | SVC |
|---|---:|---:|
| Accuracy | 84.50% | 84.50% |
| Precision | 78.31% | 78.31% |
| Recall | 83.33% | 83.33% |
| F1-Score | 80.75% | 80.75% |

### Confusion Matrix

Both models produced identical predictions:

| | Predicted: No Heart Disease (0) | Predicted: Heart Disease (1) |
|---|---:|---:|
| Actual: No Heart Disease (0) | 104 (TN) | 18 (FP) |
| Actual: Heart Disease (1) | 13 (FN) | 65 (TP) |

### Results Interpretation

Both baseline models achieved an accuracy of **84.5%** and an F1-score of approximately **80.75%**.

Looking more closely at the positive class (heart disease):

- **Precision (78.31%):** Of all observations predicted as having heart disease, approximately 78% were actually positive.
- **Recall (83.33%):** The models correctly identified approximately 83% of all actual positive cases.
- **F1-Score (80.75%):** This represents the balance between precision and recall.

The confusion matrix shows that both models correctly classified 169 out of 200 observations. However, they also produced 18 false positives and 13 false negatives.

### Conclusion

The Logistic Regression and SVC baseline models achieved identical results across all evaluated metrics. At this stage, neither model demonstrates a performance advantage over the other.

These baseline results will serve as a reference point for evaluating the models after hyperparameter tuning.

### Best Model Evaluation

## Hyperparameter Tuning – Model Evaluation

After evaluating the baseline models, GridSearchCV was used to find better hyperparameter configurations for Logistic Regression and Support Vector Classification.

The models were tuned using 3-fold cross-validation on the training dataset. The F1-score was selected as the optimization metric to balance precision and recall.

### Best Hyperparameters

| Model | Best Hyperparameter | Best Cross-Validation F1 |
|---|---|---:|
| Logistic Regression | `solver: lbfgs` | 82.15% |
| SVC | `loss: hinge` | 82.11% |

### Test Set Performance

Both tuned models were evaluated on the same independent test dataset containing 200 observations.

| Metric | Logistic Regression | SVC |
|---|---:|---:|
| Accuracy | 84.50% | **86.00%** |
| Precision | 78.31% | **81.25%** |
| Recall | 83.33% | 83.33% |
| F1-Score | 80.75% | **82.28%** |

### Confusion Matrix Comparison

**Logistic Regression**

| | Predicted: 0 | Predicted: 1 |
|---|---:|---:|
| Actual: 0 | 104 | 18 |
| Actual: 1 | 13 | 65 |

**Support Vector Classifier**

| | Predicted: 0 | Predicted: 1 |
|---|---:|---:|
| Actual: 0 | 107 | 15 |
| Actual: 1 | 13 | 65 |

### Results Interpretation

The tuned SVC achieved slightly better test performance than Logistic Regression.

Key observations:

- SVC achieved an accuracy of 86%, compared with 84.5% for Logistic Regression.
- SVC achieved a higher F1-score (82.28% versus 80.75%).
- Both models achieved the same recall of 83.33%, identifying 65 of the 78 positive cases.
- SVC produced 15 false positives, compared with 18 for Logistic Regression.
- Both models produced 13 false negatives.

Although SVC performed slightly better on the test dataset, the cross-validation F1-scores were almost identical. Therefore, the performance difference should not be overstated.

### Conclusion

Based on the evaluated test metrics, SVC is the slightly better-performing model among the two tuned classifiers.

It achieved higher accuracy, precision, and F1-score while maintaining the same recall as Logistic Regression.

For this project, SVC will be considered the preferred model for further comparison. However, additional evaluation and validation would be necessary before making any claims about its reliability in real-world medical applications.

*Note: This is an educational machine learning project. The models have not been clinically validated and should not be used for medical diagnosis.*