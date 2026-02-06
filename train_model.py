import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from joblib import dump

# Load your dataset
df = pd.read_csv("car_dataset.csv")  # replace with your dataset path

# Features & target
X = df[['Year', 'Driven_Wheels', 'city mpg', 'Transmission Type', 'highway MPG']]
y = df['MSRP']  # replace with your target column

# Preprocessing
numeric_features = ['Year', 'city mpg', 'highway MPG']
categorical_features = ['Driven_Wheels', 'Transmission Type']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor())
])

# Train model
model_pipeline.fit(X, y)

# Save pipeline
dump(model_pipeline, "model_pipeline.joblib")
print("✅ model_pipeline.joblib saved successfully!")
