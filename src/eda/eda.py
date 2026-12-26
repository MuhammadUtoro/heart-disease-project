# %%
## Exploratory Data Analysis (EDA)
%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
# %%
## Load a cleaned dataset
df = pd.read_csv('../../data/processed/cleaned_dataset.csv', na_values='?')
# %%
## Data overview
df.info()
# %%
## Data types
df.dtypes
# %%
## Data shape
df.shape
# %%
## Check duplicate rows
df[df.duplicated()]
# %%
## Check null values
df.isnull().sum()
# %%
## Descriptive statistics
df.describe()
# %%
from data_profiling import ProfileReport
# %%
## ydata profiling
profile = ProfileReport(df, title='Profiling Report')
profile.to_file('heart_disease.html')
# %%
## We split the categorical and numerical features
categorical_feats = df.select_dtypes(
  include=['object']
).columns

numerical_feats = df.select_dtypes(
  include=['int64', 'float64']
).columns
# %%
## Numerical features - histogram
for col in numerical_feats:
  plt.figure(figsize=(10, 8))
  sns.histplot(data=df, x=col, kde=True)
  plt.title(f'Distribution of {col}')
  plt.show()
# %%
## Categorical featurs - countplot
for col in categorical_feats:
  plt.figure(figsize=(10, 8))
  sns.countplot(data=df, x=col)
  plt.title(f'Distribution of {col}')
  plt.show()
# %%
## Heatmap
corr = df.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(
  corr,
  annot=True,
  cmap='coolwarm',
  fmt='.2f',
  linewidths=0.5
)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()
# %%
## Boxplot
for col in numerical_feats:
  plt.figure(figsize=(8,6))
  sns.boxplot(data=df, x=col)
  plt.title(f'Boxplot of {col}')
  plt.tight_layout()
  plt.show()
# %%
## Bivariate Analysis
## Scatterplot
plt.figure(figsize=(8,6))
sns.scatterplot(
  data=df,
  x='cholesterol',
  y='exercise_hours',
  hue='heart_disease'
)
plt.title('Scatterplot Age vs Cholesterol')
plt.show()
# %%
## Multivariate Analysis
## Pairplot
plt.figure(figsize=(16,12))
sns.pairplot(data=df, hue='heart_disease')
plt.show()
# %%
plt.figure(figsize=(8,6))
sns.histplot(data=df, x='age', kde=True, bins=5)
plt.title('Distribution for Age - 20 bins')
plt.tight_layout()
plt.show()
# %%
plt.figure(figsize=(8,6))
sns.boxplot(data=df, x='heart_rate')
plt.tight_layout()
plt.show()
# %%
