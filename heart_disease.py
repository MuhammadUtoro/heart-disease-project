#%%
# We are going to practice the logistic regression again with heart disese dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# %%
# This is going to be a binary classification witht the target column of heart_disease
# Read the dataset
df_raw = pd.read_csv("heart_disease_dataset.csv", encoding="latin1")
df_raw.head(5)
# %%
# Get the general info
df_raw.info()
# %%
# We can see that alcohol intake column has about 40% missing. So, we would drop the column
df_raw = df_raw.drop(['Alcohol Intake'], axis=1)
df_raw.isnull().sum()
# %%
# For the sake of practice, we rename the Column Name to column_name
df_raw.columns = df_raw.columns.str.replace(
    " ", "_"
).str.lower()
# %%
# Split categorical and numerical
df_raw.info()
numerical_cols = [
    "age",
    "cholesterol",
    "blood_pressure",
    "heart_rate",
    "exercise_hours",
    "stress_level",
    "blood_sugar"
]

categorical_cols = [
    "gender",
    "smoking",
    "family_history",
    "diabetes",
    "obesity",
    "exercise_induced_angina",
    "chest_pain_type"
]
# %%
# Observe statistical overview for numerical cols
df_raw[numerical_cols].describe()
# %%
# Observe data distribution - normal or skew
for cols in numerical_cols:
    plt.figure()
    plt.hist(df_raw[cols])
    plt.title(f"{cols} Data Distribution")
    plt.show()
# We can assume that the data is about normally distributed
# %%
# Observe correlation matrix - only for numerical
corr_mat = df_raw.corr(numeric_only=True)
# %%
# Visualise using seaborn
sns.heatmap(corr_mat, annot=True, cmap='coolwarm')
# %%
# Convert categorical into numerical
df_raw[categorical_cols].head(5)

# Binary encoding for these catgories
gender_map = {
    "Male": 1,
    "Female": 0
}

eia_map = {
    "No": 0,
    "Yes": 1
}

family_history_map = {
    "No": 0,
    "Yes": 1
}

# %%
# For all others categorical, we use One-Hot encoding
df_raw = pd.get_dummies(df_raw, columns=["chest_pain_type", "smoking"])
# %%
df_raw.head(5)
# %%
df_raw["gender"] = df_raw["gender"].map(
    gender_map
)
# %%
df_raw["exercise_induced_angina"] = df_raw["exercise_induced_angina"].map(
    eia_map
)

df_raw['family_history'] = df_raw["family_history"].map(
    family_history_map
)

# %%
df_raw["diabetes"] = df_raw["diabetes"].map(
    family_history_map
)

df_raw['obesity'] = df_raw["obesity"].map(
    family_history_map
)
# %%
df_raw.head(5)
# %%
# To make data consistent, we convert the one-hot encoding column into 0/1
boolean_cols = df_raw.select_dtypes(include="bool").columns
df_raw[boolean_cols] = df_raw[boolean_cols].astype(int)
df_raw[boolean_cols].head(5)
# %%
# Make a copy first
df_clean = df_raw.copy()
# %%
# Split into features and target
X = df_clean.drop(["heart_disease"], axis=1)
y = df_clean["heart_disease"]
X, y
# %%
# Split data into train and test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.2
)

# %%
# Since the first model is the logistic regression, which is susceptible to scaling,
# we'll scale the value
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# %%
# Logistic Regression
from sklearn.linear_model import LogisticRegression

log_reg = LogisticRegression(
    max_iter=100,
    class_weight="balanced",
    random_state=42
)
# %%
# Train (fit) the model
log_reg.fit(X_train_scaled, y_train)
# %%
# Predict
y_pred = log_reg.predict(X_test_scaled)
# %%
# Check score
log_reg.score(X_test_scaled, y_test)
# %%
# Since this is logistic regression, accuracy score isn't the only parameter
# Classification report
from sklearn.metrics import classification_report, confusion_matrix
confusion_matrix(y_test, y_pred)
#
#  %%
print(classification_report(y_test, y_pred=y_pred))
# %%
# Let's analyse the result first:
# When the model predicts no heart disease, it is correct 92% of the time
# When the model predicts heart disease, it is correct 82%
# For all actual no heart disease, the model found 86% correctly. In this case,
# predicting people with heart disease when they actually healthy is quite dangerous
# For all heart disease, the model found 89% correctly and this is even worse,
# where predicting people with actual heart disease as healthy.
# %%
# Use Random Forest model to compare
from sklearn.ensemble import RandomForestClassifier
rand_for = RandomForestClassifier(
    random_state=42,
)
# %%
# We use the unscaled data
rand_for.fit(X_train, y_train)
# %%
y_pred = rand_for.predict(X_test)
# %%
# Score
rand_for.score(X_test, y_test)
# %%
# Classification report and Confusion matrix
print(confusion_matrix(y_test, y_pred))

# %%
print(classification_report(y_test, y_pred))
# %%
print(X.columns)
# %%
print(X.shape)
print(X_train.shape)
print(X_test.shape)
# %%
# Check importance
importance = pd.Series(
    rand_for.feature_importances_,
    index=X.columns).sort_values(ascending=False)

print(importance)
# %%
import matplotlib.pyplot as plt

plt.scatter(
    X["age"],
    X["cholesterol"],
    c=y
)

plt.xlabel("Age")
plt.ylabel("Cholesterol")
plt.show()
# %%
# Check with Decision Tree
from sklearn.tree import DecisionTreeClassifier

tree = DecisionTreeClassifier(
    max_depth=2,
    random_state=42
)
# %%
tree.fit(X_train, y_train)
# %%
y_pred = tree.predict(X_test)
# %%
tree.score(X_test, y_test)
# %%
print(confusion_matrix(y_test, y_pred))

print(classification_report(y_test, y_pred))
# %%
