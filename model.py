import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor



# Load dataset
df = pd.read_csv("boxoffice.csv")

# Drop unnecessary columns
df = df.drop(['title','distributor', 'domestic_revenue'], axis=1)

# Encode categorical
le_genres = LabelEncoder()
le_mpaa = LabelEncoder()

df['genres'] = le_genres.fit_transform(df['genres'])
df['MPAA'] = le_mpaa.fit_transform(df['MPAA'])

# Features
X = df.drop('world_revenue', axis=1)
y = df['world_revenue']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = RandomForestRegressor(n_estimators=200)
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = r2_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(le_genres, "genre.pkl")
joblib.dump(le_mpaa, "mpaa.pkl")
joblib.dump(accuracy, "accuracy.pkl")   # SAVE ACCURACY

