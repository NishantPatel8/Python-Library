
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

# data loading
df = pd.read_csv("data.csv")   # change file name

print("\nInitial Shape:", df.shape)
print("\nFirst 5 Rows:\n", df.head())
print("\nInfo:\n")
print(df.info())

# data cleaning

# Remove duplicates
df = df.drop_duplicates()

# Clean column names
df.columns = df.columns.str.lower().str.replace(' ', '_')

# Handle missing values
print("\nMissing Values Before:\n", df.isnull().sum())

# Drop columns with more than 50% missing values
threshold = len(df) * 0.5
df = df.dropna(thresh=threshold, axis=1)

# Fill numeric columns with median
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Fill categorical columns with mode
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing Values After:\n", df.isnull().sum())

# Remove outliers in MSRP using IQR method
if 'msrp' in df.columns:
    Q1 = df['msrp'].quantile(0.25)
    Q3 = df['msrp'].quantile(0.75)
    IQR = Q3 - Q1

    df = df[(df['msrp'] >= Q1 - 1.5 * IQR) &
            (df['msrp'] <= Q3 + 1.5 * IQR)]

    print("\nOutliers Removed:\n", df['msrp'].isnull().sum())
    
    
# EDA
# Distribution of MSRP
if 'msrp' in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df['msrp'], bins=50, kde=True)
    plt.title("MSRP Distribution")
    plt.savefig("msrp_distribution.png")
    plt.close()

# Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(numeric_only=True), cmap='coolwarm')
plt.title("Correlation Matrix")
plt.savefig("correlation_heatmap.png")
plt.close()

# Top brands
if 'make' in df.columns:
    plt.figure(figsize=(10,5))
    df['make'].value_counts().head(10).plot(kind='bar')
    plt.title("Top Car Brands")
    plt.savefig("top_brands.png")
    plt.close()

# Scatter plot 
if 'engine_hp' in df.columns and 'msrp' in df.columns:
    plt.figure(figsize=(8,5))
    sns.scatterplot(x='engine_hp', y='msrp', data=df)
    plt.title("Horsepower vs Price")
    plt.savefig("hp_vs_price.png")
    plt.close()


# functional features
if 'year' in df.columns:
    df['car_age'] = 2026 - df['year']

if 'engine_hp' in df.columns and 'msrp' in df.columns:
    df['price_per_hp'] = df['msrp'] / df['engine_hp']

# One-hot encoding
df = pd.get_dummies(df, drop_first=True)


# final check
print("\nFinal Shape:", df.shape)
print("\nCleaned Data Sample:\n", df.head())


# train-test split
if 'msrp' in df.columns:
    X = df.drop('msrp', axis=1)
    y = df['msrp']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nTrain Shape:", X_train.shape)
    print("Test Shape:", X_test.shape)


# save cleaned dataset
df.to_csv("cleaned_car_data.csv", index=False)

print("\n Car Data cleaning & preprocessing completed successfully!")