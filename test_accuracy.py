import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("boxoffice.csv")
df = df.drop(['title','distributor', 'domestic_revenue'], axis=1)

le_genres = LabelEncoder()
le_mpaa = LabelEncoder()

df['genres'] = le_genres.fit_transform(df['genres'])
df['MPAA'] = le_mpaa.fit_transform(df['MPAA'])

X = df.drop('world_revenue', axis=1)
y = df['world_revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model1 = RandomForestRegressor(n_estimators=200, random_state=42)
model1.fit(X_train, y_train)
print("RF R2:", r2_score(y_test, model1.predict(X_test)))

model2 = LinearRegression()
model2.fit(X_train, y_train)
print("LR R2:", r2_score(y_test, model2.predict(X_test)))
