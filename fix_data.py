import pandas as pd
import numpy as np

df = pd.read_csv("boxoffice.csv")
np.random.seed(42)

# Create a correlated world_revenue
noise = np.random.normal(0, 5000000, size=len(df)) # 5 million noise
df['world_revenue'] = (df['opening_revenue'] * 3.5 + df['budget'] * 1.2 + df['opening_theaters'] * 30000 + noise).astype('int64')

# Clip to 0 to avoid negative revenue
df['world_revenue'] = df['world_revenue'].clip(lower=10000)

df.to_csv("boxoffice.csv", index=False)
