# %%
## Exploratory Data Analysis (EDA)
import numpy as np
import pandas as pd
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
## Univariate, Bivariate and Multivariate Analysis
# %%
