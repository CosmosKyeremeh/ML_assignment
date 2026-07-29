import pandas as pd

df = pd.read_csv("customers.csv")

print(df.shape)          # rows, columns
print(df.head())         # first 5 rows
print(df.info())         # column types + non-null counts
print(df.describe())     # mean/std/min/max for numeric columns
print(df.isnull().sum()) # missing values per column
