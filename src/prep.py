import pandas as pd
from sklearn.preprocessing import StandardScaler

def load(path):
    df = pd.read_csv(path)
    print("\n[MODULE 1] DATA INSPECTION")
    print(f"Shape: {df.shape}")
    print(df.head(3))
    return df

def clean(df):
    print("\n[MODULE 2] CLEANING")
    print("Missing:", df.isnull().sum().sum())
    df = df.drop_duplicates()
    print("After dedup:", df.shape)
    return df

def split(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]
    print("\n[MODULE 2] LABEL DISTRIBUTION")
    print(y.value_counts())
    return X, y

def scale(X, fit=False, scaler=None):
    if fit:
        scaler = StandardScaler()
        X["Amount"] = scaler.fit_transform(X[["Amount"]])
        return X, scaler
    else:
        X["Amount"] = scaler.transform(X[["Amount"]])
        return X