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
