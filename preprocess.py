# Import libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

# Load Titanic dataset
# Replace the path with your Titanic.csv file
df = pd.read_csv("train.csv")

# Display first five rows
print("Original Dataset")
print(df.head())

# -----------------------------
# Check Missing Values
# -----------------------------
print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------
# Handle Missing Values
# -----------------------------

# Fill Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill Embarked with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Fill Fare with median (if missing)
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# Drop Cabin column (many missing values)
if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

# -----------------------------
# Remove Duplicates
# -----------------------------
df.drop_duplicates(inplace=True)

# -----------------------------
# Encode Categorical Variables
# -----------------------------
encoder = LabelEncoder()

df['Sex'] = encoder.fit_transform(df['Sex'])          # male=1, female=0
df['Embarked'] = encoder.fit_transform(df['Embarked'])

# -----------------------------
# Standardization
# -----------------------------
scaler = StandardScaler()

df[['Age', 'Fare']] = scaler.fit_transform(df[['Age', 'Fare']])

# -----------------------------
# Normalization
# -----------------------------
normalizer = MinMaxScaler()

df[['SibSp', 'Parch']] = normalizer.fit_transform(df[['SibSp', 'Parch']])

# -----------------------------
# Check Processed Dataset
# -----------------------------
print("\nProcessed Dataset")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nSummary Statistics")
print(df.describe())