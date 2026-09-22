import pandas as pd

# Load ToxCast dataset
df = pd.read_csv("data/toxcast_data.csv")

print("================================")
print("       ToxCast Dataset")
print("================================")

print("\nDataset shape:")
print(df.shape)

print("\nNumber of molecules:")
print(len(df))

print("\nNumber of columns:")
print(len(df.columns))

print("\nFirst 10 columns:")
for i, column in enumerate(df.columns[:10]):
    print(i, "->", column)

print("\nFirst 5 rows:")
print(df.head())


print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nTotal values:")
print(df.size)

print("\nPercentage missing:")
missing_percentage = (
    df.isnull().sum().sum() / df.size
) * 100

print(f"{missing_percentage:.2f}%")
