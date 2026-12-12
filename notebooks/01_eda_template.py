"""Template: run after you download Findex Nigeria CSV.
Replace filename, print shape, value_counts for target, check missing."""
import pandas as pd
df = pd.read_csv("data/nigeria/findex_2025_nigeria.csv")
print(df.shape)
print(df.columns.tolist())
print(df.head())
