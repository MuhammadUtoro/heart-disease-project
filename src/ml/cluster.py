## Module to train unsupervised learning - We'll use KMeans and DBScan
# %%
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# %%
## Load processed data
df = pd.read_csv('../../data/processed/cleaned_dataset.csv')
# %%
df.info()
# %%
## Pipeline for numerical and categorical
## Numerical we do scaling and imputer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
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

numerical_pipeline = Pipeline(steps=[
  ('imputer', SimpleImputer(strategy='median')),
  ('scaler', StandardScaler())
])

## Categorical we do imputer and One-Hot Encoding
categorical_pipeline = Pipeline(steps=[
  ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
  ('ohe', OneHotEncoder(handle_unknown='ignore'))
])
# %%
## Using column Transformer
preprocessor = ColumnTransformer(transformers=[
  ('numerical', numerical_pipeline, numerical_feats),
  ('categorical', categorical_pipeline, categorical_feats)
])
# %%
## Exclude the target
X = df.drop('heart_disease', axis=1)
# %%
## Train
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

kmeans_pipeline = Pipeline(steps=[
  ('prepro', preprocessor),
  ('kmeans', KMeans(n_clusters=2, random_state=42, n_init=100))
])
# %%
## Fit - We'll use fit_predict()
clusters = kmeans_pipeline.fit_predict(X)
# %%
## Evaluate
X_transformed = kmeans_pipeline.named_steps['prepro'].transform(
  X
)
score = silhouette_score(X_transformed, clusters)
print(f'Silhouette Scores: {score}')
# %%
## Compare multiple K values
for k in range(2, 9):
  pipeline = Pipeline(steps=[
    ('prepro', preprocessor),
    ('kmeans', KMeans(
      n_clusters=k,
      random_state=42,
      n_init=100
    ))
  ])

  clusters = pipeline.fit_predict(X)
  X_transformed = pipeline.named_steps['prepro'].transform(X)
  score = silhouette_score(X_transformed, clusters)
  print(f'K = {k}, silhouette score: {score}')
# %%
## Elbow method
inertia_scores = []
for k in range(2, 9):
  pipeline = Pipeline(steps=[
    ('prepro', preprocessor),
    ('kmeans', KMeans(
      n_clusters=k,
      random_state=42,
      n_init=100
    ))
  ])

  pipeline.fit(X)
  inertia = pipeline.named_steps['kmeans'].inertia_
  inertia_scores.append(inertia)
  print(f'K = {k}, inertia scores: {inertia:.2f}')

## Plot Elbow
plt.figure(figsize=(10,8))
plt.plot(range(2, 9), inertia_scores, marker='o')
plt.xlabel('Number oc Clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method')
plt.xticks(range(2, 9))
plt.grid(True)
plt.tight_layout()
plt.show()
# %%
